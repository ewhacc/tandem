// Doorbell thread of the standalone helper daemon (moe_w2_helper_rocm.py), vendor-neutral: the same
// protocol as moe_w2_cpu.cpp's w2e_create_gpu. The main GPU writes the doorbell glob[0] = seq * 128 + key
// and the key's token count T to header word 2; this thread launches the captured graph of (key, bucket
// of T) and, ack mode 0, queues a stream write of seq to the key's ack word (header word 1). Ack mode 1:
// the graph acks itself (its last kernel). api 0 = CUDA driver (libcuda.so.1), api 1 = HIP
// (libamdhip64.so), resolved with dlopen so one source builds without either SDK.
//   g++ -O2 -std=c++17 -shared -fPIC -o x.so moe_w2_helper_launch.cpp -ldl -lpthread
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

namespace {
typedef int (*launch_fn)(void*, void*);                        // cuGraphLaunch / hipGraphLaunch
typedef int (*write_fn)(void*, uint64_t, uint32_t, unsigned);  // cuStreamWriteValue32 / hipStreamWriteValue32
typedef int (*ctx_fn)(void*);                                  // cuCtxSetCurrent
typedef int (*dev_fn)(int);                                    // hipSetDevice

uint64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void cpu_relax() {
#if defined(__x86_64__)
  __builtin_ia32_pause();
#endif
}

struct L {
  int api = 0, ack = 0, cpu = -1, nkeys = 0, nb = 0, tmax = 0;
  launch_fn launch = nullptr;
  write_fn write = nullptr;
  ctx_fn setctx = nullptr;
  dev_fn setdev = nullptr;
  uint64_t ctx_or_dev = 0;
  volatile int64_t* glob = nullptr;
  volatile int32_t* hdr = nullptr;    // host view of the header block (T in word 2)
  uint64_t ack_base = 0;              // device address of header word 0 (key stride 16 words)
  void* stream = nullptr;
  std::vector<void*> exec;            // [key * nb + bucket]
  std::vector<int> bucket;            // T -> bucket index
  std::thread th;
  std::atomic<bool> stop{false};
  uint64_t n = 0, call_ns = 0, call_max = 0, n_err = 0, last_err = 0;
  uint64_t busy_ns = 0, busy_to = 0;   // launch -> ack seen (jobs are serial per device)

  void loop() {
    if (cpu >= 0) {
      cpu_set_t s;
      CPU_ZERO(&s);
      CPU_SET(cpu, &s);
      pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
    }
    if (api == 0) setctx((void*)(uintptr_t)ctx_or_dev);
    else setdev((int)ctx_or_dev);
    int64_t last = glob[0];
    long idle = 0;
    auto t_idle = std::chrono::steady_clock::now();
    while (!stop.load(std::memory_order_relaxed)) {
      int64_t v = glob[0];
      if (v == last) {
        // as moe_w2_cpu.cpp's IdleWait: spin, then 20 us sleeps, 1 ms after 5 s idle
        if (++idle <= 2000000) { cpu_relax(); continue; }
        auto now = std::chrono::steady_clock::now();
        if (idle == 2000001) t_idle = now;
        bool deep = now - t_idle > std::chrono::seconds(5);
        std::this_thread::sleep_for(std::chrono::microseconds(deep ? 1000 : 20));
        continue;
      }
      idle = 0;
      last = v;
      std::atomic_thread_fence(std::memory_order_acquire);
      int key = (int)(v & 127);
      uint32_t seq = (uint32_t)(v >> 7);
      if (key >= nkeys) { n_err++; continue; }
      int T = hdr[(size_t)key * 16 + 2];
      T = T < 1 ? 1 : (T > tmax ? tmax : T);
      uint64_t t0 = now_ns();
      int rc = launch(exec[(size_t)key * nb + bucket[T]], stream);
      if (ack == 0 && rc == 0)
        rc = write(stream, ack_base + (uint64_t)key * 64 + 4, seq, 0);
      uint64_t dt = now_ns() - t0;
      if (rc) { n_err++; last_err = (uint64_t)rc; }
      n++;
      call_ns += dt;
      if (dt > call_max) call_max = dt;
      if (rc == 0) {
        // the graph (or the stream write) acks with seq in header word 1; the engine
        // rings this device again only after it, so waiting here delays nothing
        volatile int32_t* a = hdr + (size_t)key * 16 + 1;
        while ((uint32_t)*a != seq) {
          cpu_relax();
          if (now_ns() - t0 > 200000000ull) { busy_to++; break; }
        }
        busy_ns += now_ns() - t0;
      }
    }
  }
};
}  // namespace

extern "C" {
// returns nullptr when the vendor library or a symbol is missing
void* hl_create(int api, int ack, uint64_t ctx_or_dev, void* stream, void* glob, void* hdr, uint64_t ack_base,
                const uint64_t* execs, int nkeys, int nb, const int* bucket, int tmax, int cpu) {
  const char* name = api == 0 ? "libcuda.so.1" : "libamdhip64.so";
  void* lib = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
  if (!lib) return nullptr;
  L* e = new L();
  e->api = api; e->ack = ack; e->cpu = cpu; e->nkeys = nkeys; e->nb = nb; e->tmax = tmax;
  if (api == 0) {
    e->launch = (launch_fn)dlsym(lib, "cuGraphLaunch");
    e->write = (write_fn)dlsym(lib, "cuStreamWriteValue32_v2");
    if (!e->write) e->write = (write_fn)dlsym(lib, "cuStreamWriteValue32");
    e->setctx = (ctx_fn)dlsym(lib, "cuCtxSetCurrent");
    if (!e->launch || !e->write || !e->setctx) { delete e; return nullptr; }
  } else {
    e->launch = (launch_fn)dlsym(lib, "hipGraphLaunch");
    e->write = (write_fn)dlsym(lib, "hipStreamWriteValue32");
    e->setdev = (dev_fn)dlsym(lib, "hipSetDevice");
    if (!e->launch || !e->setdev || (ack == 0 && !e->write)) { delete e; return nullptr; }
  }
  e->ctx_or_dev = ctx_or_dev;
  e->stream = stream;
  e->glob = (volatile int64_t*)glob;
  e->hdr = (volatile int32_t*)hdr;
  e->ack_base = ack_base;
  for (int i = 0; i < nkeys * nb; i++) e->exec.push_back((void*)(uintptr_t)execs[i]);
  e->bucket.assign(bucket, bucket + tmax + 1);
  e->th = std::thread(&L::loop, e);
  return e;
}

// out: jobs, launch+write call ns (sum), max call ns, errors, last error code, busy ns
// (launch -> ack, sum), ack waits over 200 ms
void hl_stats(void* p, uint64_t* out) {
  L* e = (L*)p;
  out[0] = e->n; out[1] = e->call_ns; out[2] = e->call_max; out[3] = e->n_err; out[4] = e->last_err;
  out[5] = e->busy_ns; out[6] = e->busy_to;
}

void hl_destroy(void* p) {
  L* e = (L*)p;
  e->stop.store(true);
  e->th.join();
  delete e;
}
}
