// Qwen3.8 PLE n-gram rows from the checkpoint files (ple_files.py): the same
// host-fetcher protocol as the DeepSeek-V4.1 Engram one (deepseek_v41/common/
// engram_files.cpp), for one table stored as N row shards (ngram_embedding.
// shard_{i}.weight, F8_E4M3 [shard_rows, vb]) spread over several files.
//
// Pinned block: hdr (i32: 0 request seq, 1 ack seq, 2 rows), req (i32 global
// table rows, -1 = not this rank's / padding) and the landing rows (vb bytes
// each). The master thread polls the request seq; a new request is split over
// the pool (rows in parallel, so cold pages fault concurrently), then acked.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <immintrin.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Fetch {
  std::vector<const uint8_t*> seg;   // shard i: first row
  std::vector<int64_t> seg_rows;
  int64_t shard_rows = 0;            // rows per shard (all but maybe the last)
  std::vector<void*> maps;
  std::vector<size_t> map_len;
  size_t vb = 0;
  volatile int32_t* hdr = nullptr;
  const int32_t* req = nullptr;
  uint8_t* lv = nullptr;
  int32_t served = 0;
  int n_thr = 1;
  int rows = 0;
  std::atomic<uint64_t> gen{0};
  std::atomic<int> done{0};
  std::atomic<bool> stop{false};
  std::vector<std::thread> th;
  std::thread master;
  std::atomic<uint64_t> n_req{0}, n_rows{0}, busy_ns{0}, max_ns{0};

  void part(int tid) {
    long lo = (long)rows * tid / n_thr, hi = (long)rows * (tid + 1) / n_thr;
    for (long i = lo; i < hi; i++) {
      int64_t r = req[i];
      int64_t s = r >= 0 ? r / shard_rows : -1;
      int64_t k = r - s * shard_rows;
      if (r < 0 || s >= (int64_t)seg.size() || k >= seg_rows[s]) {
        memset(lv + i * vb, 0, vb);
        continue;
      }
      memcpy(lv + i * vb, seg[s] + (size_t)k * vb, vb);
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

  void job(int32_t seq) {
    auto t0 = std::chrono::steady_clock::now();
    std::atomic_thread_fence(std::memory_order_acquire);
    rows = hdr[2];
    done.store(0, std::memory_order_relaxed);
    gen.fetch_add(1, std::memory_order_acq_rel);
    part(0);
    while (done.load(std::memory_order_acquire) < n_thr - 1) _mm_pause();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    hdr[1] = seq;
    served = seq;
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
      int32_t s = hdr[0];
      if (s != served) { job(s); idle = 0; continue; }
      if (++idle > 2000000) std::this_thread::sleep_for(std::chrono::microseconds(20));
      else _mm_pause();
    }
  }

  void unmap() {
    for (size_t i = 0; i < maps.size(); i++)
      if (maps[i]) munmap(maps[i], map_len[i]);
  }
};

}  // namespace

extern "C" {

// n_files distinct files (mapped once each); n_seg shards: file index, data
// offset, rows. Returns null on a mapping failure.
void* pf_create(int n_files, const char** path, int n_seg, const int32_t* seg_file,
                const int64_t* seg_off, const int64_t* seg_rows, int64_t shard_rows,
                void* hdr, void* req, void* lv, uint64_t vb, int n_thr) {
  Fetch* f = new Fetch();
  f->vb = vb;
  f->shard_rows = shard_rows;
  f->n_thr = n_thr < 1 ? 1 : n_thr;
  for (int i = 0; i < n_files; i++) {
    int fd = open(path[i], O_RDONLY);
    struct stat st;
    void* p = MAP_FAILED;
    if (fd >= 0 && fstat(fd, &st) == 0)
      p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (fd >= 0) close(fd);
    if (p == MAP_FAILED) { f->unmap(); delete f; return nullptr; }
    madvise(p, (size_t)st.st_size, MADV_RANDOM);   // rows are scattered: no readahead
    f->maps.push_back(p);
    f->map_len.push_back((size_t)st.st_size);
  }
  for (int s = 0; s < n_seg; s++) {
    f->seg.push_back((const uint8_t*)f->maps[seg_file[s]] + seg_off[s]);
    f->seg_rows.push_back(seg_rows[s]);
  }
  f->hdr = (volatile int32_t*)hdr;
  f->req = (const int32_t*)req;
  f->lv = (uint8_t*)lv;
  f->served = f->hdr[0];
  for (int t = 1; t < f->n_thr; t++) f->th.emplace_back(&Fetch::worker, f, t);
  f->master = std::thread(&Fetch::master_loop, f);
  return f;
}

void pf_stats(void* p, uint64_t* out) {
  Fetch* f = (Fetch*)p;
  out[0] = f->n_req; out[1] = f->n_rows; out[2] = f->busy_ns; out[3] = f->max_ns;
}

void pf_destroy(void* p) {
  Fetch* f = (Fetch*)p;
  f->stop = true;
  f->master.join();
  for (auto& t : f->th) t.join();
  f->unmap();
  delete f;
}

}  // extern "C"
