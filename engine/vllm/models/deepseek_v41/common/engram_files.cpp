// Engram rows from the package files (engram_files.py): a host fetcher that
// serves the GPU's per-step row requests from mmap'd tables, so the tables
// live in the page cache / on NVMe instead of pinned RAM.
//
// Per layer a pinned block: hdr (i32: 0 request seq, 1 ack seq, 2 rows),
// req (i32 table rows), landing values (vb bytes/row) and scales (sb).
// The master thread polls every layer's request seq; a new one is split
// over the pool (rows in parallel, so cold pages fault concurrently), then
// acked. Out-of-range rows (padding, dead ids) land as zeros.
//
// Cold rows: a row is 136 bytes in two files, i.e. two 4 KiB disk reads. The
// scales (6 % of the table) are read into RAM at the start, and a thread asks
// for all value pages of its part before it copies the first row, so the disk
// sees them at once instead of one per thread (cold rows 3-4x faster). Asking
// costs a system call per page, also for a cached one, so each layer keeps a
// bitmap of the pages it has touched. The map is cleared every few seconds:
// the kernel may have dropped pages meanwhile (a stale bit only costs an
// ordinary page fault).
//
// Decode steps ask for few rows: the first SMALL_THR threads serve them and
// poll. Further threads help only with requests of BIG_ROWS rows or more
// (prompts, large batches) and otherwise sleep in a futex, so that they do not
// take CPU time from the CPU experts.
#include <fcntl.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <immintrin.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

struct Layer {
  const uint8_t* w = nullptr;   // values table (file mapping + data offset)
  const uint8_t* s = nullptr;   // scales table
  int64_t n_rows = 0;
  volatile int32_t* hdr = nullptr;
  const int32_t* req = nullptr;   // the hash ids are i32
  uint8_t* lv = nullptr;
  uint8_t* ls = nullptr;
  int32_t served = 0;
  void* maps[2] = {nullptr, nullptr};
  size_t map_len[2] = {0, 0};
  uint8_t* s_ram = nullptr;       // the scales, if they are kept in RAM
  std::vector<std::atomic<uint64_t>> seen;   // a bit per page of the values
  std::chrono::steady_clock::time_point t_seen{};
};

const size_t PAGE = 4096;
const double SEEN_S = 10;
const int SMALL_THR = 8;
const int BIG_ROWS = 512;

struct Fetch {
  std::vector<Layer> L;
  size_t vb = 0, sb = 0;
  int n_thr = 1;
  // current job
  Layer* cur = nullptr;
  bool ahead = true;
  int rows = 0;
  int n_act = 1;                      // threads on this job
  std::atomic<uint64_t> gen{0};
  std::atomic<uint32_t> gen_big{0};   // the same for the threads that sleep
  std::atomic<int> done{0};
  std::atomic<bool> stop{false};
  std::vector<std::thread> th;
  std::thread master;
  std::atomic<uint64_t> n_req{0}, n_rows{0}, busy_ns{0}, max_ns{0};

  // start the disk reads of rows lo..hi; the caller copies them afterwards
  void ask(Layer& l, long lo, long hi) {
    const uint8_t* m = (const uint8_t*)l.maps[0];
    for (long i = lo; i < hi; i++) {
      int64_t r = l.req[i];
      if (r < 0 || r >= l.n_rows) continue;
      size_t o = (size_t)(l.w - m) + (size_t)r * vb;
      for (size_t p = o / PAGE; p <= (o + vb - 1) / PAGE; p++) {
        uint64_t bit = 1ull << (p & 63);
        auto& w = l.seen[p >> 6];
        if (w.load(std::memory_order_relaxed) & bit) continue;
        w.fetch_or(bit, std::memory_order_relaxed);
        madvise((void*)(m + p * PAGE), PAGE, MADV_WILLNEED);
      }
    }
  }

  void part(int tid) {
    Layer& l = *cur;
    long lo = (long)rows * tid / n_act, hi = (long)rows * (tid + 1) / n_act;
    if (ahead && hi - lo > 1) ask(l, lo, hi);   // one row: the copy faults it in
    for (long i = lo; i < hi; i++) {
      int64_t r = l.req[i];
      if (r < 0 || r >= l.n_rows) {
        memset(l.lv + i * vb, 0, vb);
        memset(l.ls + i * sb, 0, sb);
        continue;
      }
      memcpy(l.lv + i * vb, l.w + (size_t)r * vb, vb);
      memcpy(l.ls + i * sb, l.s + (size_t)r * sb, sb);
    }
  }

  void worker(int tid) {
    uint64_t seen = 0;
    long idle = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      uint64_t g = gen.load(std::memory_order_acquire);
      if (g == seen) {
        if (++idle > 20000) std::this_thread::sleep_for(std::chrono::microseconds(20));
        else _mm_pause();
        continue;
      }
      idle = 0;
      seen = g;
      part(tid);
      done.fetch_add(1, std::memory_order_acq_rel);
    }
  }

  void helper(int tid) {
    uint32_t seen = 0;
    int idle = 0;
    while (!stop.load()) {
      uint32_t g = gen_big.load(std::memory_order_acquire);
      if (g == seen) {
        if (++idle < 500) { _mm_pause(); continue; }
        syscall(SYS_futex, (uint32_t*)&gen_big, FUTEX_WAIT_PRIVATE, seen,
                nullptr, nullptr, 0);   // returns at once if it has changed
        continue;
      }
      if (stop.load()) return;
      idle = 0;
      seen = g;
      part(tid);
      done.fetch_add(1, std::memory_order_acq_rel);
    }
  }

  void wake_helpers() {
    gen_big.fetch_add(1);
    syscall(SYS_futex, (uint32_t*)&gen_big, FUTEX_WAKE_PRIVATE, INT32_MAX,
            nullptr, nullptr, 0);
  }

  void job(Layer& l, int32_t seq) {
    auto t0 = std::chrono::steady_clock::now();
    std::atomic_thread_fence(std::memory_order_acquire);
    cur = &l;
    rows = l.hdr[2];
    if (ahead && std::chrono::duration<double>(t0 - l.t_seen).count() > SEEN_S) {
      for (auto& w : l.seen) w.store(0, std::memory_order_relaxed);
      l.t_seen = t0;
    }
    n_act = rows >= BIG_ROWS || n_thr < SMALL_THR ? n_thr : SMALL_THR;
    done.store(0, std::memory_order_relaxed);
    gen.fetch_add(1, std::memory_order_acq_rel);
    if (n_act > SMALL_THR) wake_helpers();
    part(0);
    while (done.load(std::memory_order_acquire) < n_act - 1) _mm_pause();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    l.hdr[1] = seq;
    l.served = seq;
    uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - t0).count();
    n_req++;
    n_rows += rows;
    busy_ns += ns;
    if (ns > max_ns) max_ns = ns;
  }

  void master_loop() {
    long idle = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      bool any = false;
      for (auto& l : L) {
        int32_t s = l.hdr[0];
        if (s != l.served) { job(l, s); any = true; }
      }
      if (any) { idle = 0; continue; }
      if (++idle > 2000000) std::this_thread::sleep_for(std::chrono::microseconds(20));
      else _mm_pause();
    }
  }
};

const uint8_t* map_file(const char* path, int64_t off, Layer& l, int k) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) return nullptr;
  struct stat st;
  if (fstat(fd, &st) != 0) { close(fd); return nullptr; }
  void* p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) return nullptr;
  madvise(p, (size_t)st.st_size, MADV_RANDOM);   // rows are scattered: no readahead
  l.maps[k] = p;
  l.map_len[k] = (size_t)st.st_size;
  return (const uint8_t*)p + off;
}

// The scales in RAM instead of the page cache; false: no memory / read error.
bool load_scales(const char* path, int64_t off, Layer& l, size_t len) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) return false;
  void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) { close(fd); return false; }
  madvise(p, len, MADV_HUGEPAGE);
  const int T = 8;
  std::atomic<bool> ok{true};
  std::vector<std::thread> th;
  for (int t = 0; t < T; t++)
    th.emplace_back([&, t] {
      size_t a = len / T * t, b = t == T - 1 ? len : len / T * (t + 1);
      while (a < b && ok) {
        size_t n = b - a < (8u << 20) ? b - a : (8u << 20);
        ssize_t g = pread(fd, (char*)p + a, n, (off_t)(off + a));
        if (g <= 0) ok = false; else a += (size_t)g;
      }
    });
  for (auto& t : th) t.join();
  posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);   // no second copy in the cache
  close(fd);
  if (!ok) { munmap(p, len); return false; }
  l.s_ram = (uint8_t*)p;
  l.s = l.s_ram;
  return true;
}

}  // namespace

extern "C" {

// layer i: values file + data offset, scales file + data offset, rows; its
// pinned hdr / req / landing blocks. fast: scales in RAM, all reads of a
// request at once. Returns null on a mapping failure.
void* ef_create(int n_layers, const char** wpath, const int64_t* woff,
                const char** spath, const int64_t* soff, const int64_t* n_rows,
                void** hdr, void** req, void** lv, void** ls, uint64_t vb,
                uint64_t sb, int n_thr, int fast) {
  Fetch* f = new Fetch();
  f->vb = vb; f->sb = sb;
  f->n_thr = n_thr < 1 ? 1 : n_thr;
  f->ahead = fast != 0;
  f->L.resize(n_layers);
  for (int i = 0; i < n_layers; i++) {
    Layer& l = f->L[i];
    l.w = map_file(wpath[i], woff[i], l, 0);
    l.s = map_file(spath[i], soff[i], l, 1);
    if (!l.w || !l.s) {
      for (auto& m : f->L)
        for (int k = 0; k < 2; k++)
          if (m.maps[k]) munmap(m.maps[k], m.map_len[k]);
      delete f;
      return nullptr;
    }
    l.n_rows = n_rows[i];
    if (fast) {
      l.seen = std::vector<std::atomic<uint64_t>>(l.map_len[0] / PAGE / 64 + 1);
      load_scales(spath[i], soff[i], l, (size_t)n_rows[i] * sb);
    }
    l.hdr = (volatile int32_t*)hdr[i];
    l.req = (const int32_t*)req[i];
    l.lv = (uint8_t*)lv[i];
    l.ls = (uint8_t*)ls[i];
    l.served = l.hdr[0];
  }
  for (int t = 1; t < f->n_thr; t++)
    f->th.emplace_back(t < SMALL_THR ? &Fetch::worker : &Fetch::helper, f, t);
  f->master = std::thread(&Fetch::master_loop, f);
  return f;
}

void ef_stats(void* p, uint64_t* out) {
  Fetch* f = (Fetch*)p;
  out[0] = f->n_req; out[1] = f->n_rows; out[2] = f->busy_ns; out[3] = f->max_ns;
}

void ef_destroy(void* p) {
  Fetch* f = (Fetch*)p;
  f->stop = true;
  f->master.join();
  f->wake_helpers();
  for (auto& t : f->th) t.join();
  for (auto& l : f->L) {
    for (int k = 0; k < 2; k++)
      if (l.maps[k]) munmap(l.maps[k], l.map_len[k]);
    if (l.s_ram) munmap(l.s_ram, (size_t)l.n_rows * f->sb);
  }
  delete f;
}

int ef_scales_in_ram(void* p) {
  int n = 0;
  for (auto& l : ((Fetch*)p)->L) n += l.s_ram != nullptr;
  return n;
}

}  // extern "C"
