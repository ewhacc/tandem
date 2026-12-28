# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helper GPU in its own process (VLLM_MOE_W2_HELPER_PROC=1), step M0 of
docs/HELPER_PROCESS_DESIGN.md: the warm-set helper (moe_w2_helper.Helper +
the C++ doorbell launcher) runs in a daemon process; the engine side is
unchanged except that the shared blocks live in one memfd.

Engine: Arena() carves the pinned blocks the helper touches (x, ids, w,
mask, header, doorbell, y, a row staging area) out of a memfd, each slice
mmap'd and cudaHostRegister'ed (portable | mapped, so the main graph's
zero-copy kernels address it as before). start() spawns one daemon per
helper device, hands it the memfd over a UNIX socket (SCM_RIGHTS) and a
JSON config, then serves its row fetches through the staging area until
the daemon reports ready. The socket stays open; its close stops the
daemon (and a dead daemon shows as an EOF on the engine's watcher).

Daemon (python -m ...moe_w2_helper_proc <socket>): maps the same pages,
registers them in its own CUDA context, builds Helper over them, starts
w2e_create_gpu on its header/doorbell and waits for EOF.

Same device kernels, graphs and launcher as the in-process helper, so
the difference measures the process boundary only. y goes via pinned
host memory (no P2P across processes); helper prefill is off (the main
GPU computes prefill from RAM / files).
"""

import ctypes
import json
import mmap
import os
import socket
import struct
import subprocess
import sys
import threading

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_PAGE = 4096
_CUDA_BASE = 100        # = moe_w2_helper.CUDA_BASE (c<N> helper devices)
_REG_FLAGS = 1 | 2      # cudaHostRegisterPortable | cudaHostRegisterMapped


def enabled() -> bool:
    return (os.getenv("VLLM_MOE_W2_HELPER_PROC", "0") == "1"
            or os.getenv("VLLM_MOE_W2_HELPER_ROCM", "").strip() != "")


def _command(path: str, dev: int = 0):
    """(argv, env) of the daemon: M0's module under this interpreter, or
    (M3, VLLM_MOE_W2_HELPER_ROCM) the standalone daemon under the helper
    venv's python, without this process's CUDA device mask (HIP honors
    CUDA_VISIBLE_DEVICES too); M3s: a CUDA device (CUDA_BASE + N) runs the
    same daemon under this interpreter, masked to physical GPU N."""
    env = dict(os.environ)
    # ROCm daemons: the runtime's host memory (queues, signals, staging) as
    # driver-owned pages. As user pages, Linux memory compaction moves them
    # and the driver stops the card's queues for each move (M18: 9-11 s of
    # stops in one b64 run, -10%)
    env.setdefault("HSA_USERPTR_FOR_PAGED_MEM", "0")
    if os.getenv("VLLM_MOE_W2_HELPER_ROCM", "").strip() == "":
        return [sys.executable, "-m", __name__, path], env
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "moe_w2_helper_rocm.py")
    if dev >= _CUDA_BASE:
        env["CUDA_VISIBLE_DEVICES"] = str(dev - _CUDA_BASE)
        return [sys.executable, src, path], env
    py = os.getenv("VLLM_MOE_W2_HELPER_PYTHON", "")
    if not py or not os.path.exists(py):
        raise RuntimeError("VLLM_MOE_W2_HELPER_ROCM needs "
                           "VLLM_MOE_W2_HELPER_PYTHON (the helper venv's "
                           "python with a ROCm torch)")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("PYTHONPATH", None)
    return [py, src, path], env


def _register(t: torch.Tensor, size: int) -> None:
    rc = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), size, _REG_FLAGS)
    if int(rc) != 0:
        raise RuntimeError(f"cudaHostRegister failed ({rc})")


def _map(fd: int, off: int, size: int, shape, dtype):
    mm = mmap.mmap(fd, size, mmap.MAP_SHARED,
                   mmap.PROT_READ | mmap.PROT_WRITE, offset=off)
    n = 1
    for s in shape:
        n *= s
    t = torch.frombuffer(mm, dtype=dtype, count=n).view(shape)
    _lock(t, size)
    _register(t, size)
    return mm, t


_LOCK_WARNED = False


def _lock(t: torch.Tensor, size: int) -> None:
    """mlock the block. With vm.compact_unevictable_allowed=0 Linux memory
    compaction then leaves it alone; else compaction unmaps it, and the AMD
    driver stops the card's queues every time (M19: minutes of stops under
    forced compaction; the CUDA registration does not prevent it)."""
    global _LOCK_WARNED
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mlock.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    err = ("" if libc.mlock(t.data_ptr(), size) == 0
           else f"mlock failed (errno {ctypes.get_errno()}, see ulimit -l)")
    if not err and os.getenv("VLLM_MOE_W2_HELPER_ROCM", "").strip():
        try:
            with open("/proc/sys/vm/compact_unevictable_allowed") as f:
                if f.read().strip() != "0":
                    err = "vm.compact_unevictable_allowed is not 0"
        except OSError:
            pass
    if err and not _LOCK_WARNED:
        _LOCK_WARNED = True
        logger.warning("moe_w2 helper: %s: Linux memory compaction can pause "
                       "the AMD helper cards. Fix: sudo sysctl -w "
                       "vm.compact_unevictable_allowed=0", err)


class Arena:
    """Pinned shared-memory blocks for the helper daemons (engine side)."""

    def __init__(self):
        self.fd = os.memfd_create("tandem-helper")
        self.off = 0
        self.spec = []          # (name, offset, shape, dtype name)
        self.maps = []

    def alloc(self, name: str, shape, dtype) -> torch.Tensor:
        shape = tuple(int(s) for s in shape)
        n = 1
        for s in shape:
            n *= s
        size = max(_PAGE, -(-n * dtype.itemsize // _PAGE) * _PAGE)
        os.ftruncate(self.fd, self.off + size)
        mm, t = _map(self.fd, self.off, size, shape, dtype)
        t.zero_()
        self.maps.append(mm)
        self.spec.append((name, self.off, shape, str(dtype).split(".")[-1]))
        self.off += size
        return t


_ARENA = None


def arena() -> Arena:
    global _ARENA
    if _ARENA is None:
        _ARENA = Arena()
    return _ARENA


def pinned(shape, dtype, name: str) -> torch.Tensor:
    """A pinned block: in the shared arena when the helper runs as a
    process, else ordinary pinned memory."""
    if enabled() or os.getenv("VLLM_MOE_W2_HELPER_ARENA", "0") == "1":
        # (VLLM_MOE_W2_HELPER_ARENA=1: the arena in-process too, an A/B
        # of the memory kind alone)
        return arena().alloc(name, shape, dtype)
    return torch.zeros(shape, dtype=dtype, pin_memory=True)


def _send(sock, obj) -> None:
    b = json.dumps(obj).encode()
    sock.sendall(struct.pack("<I", len(b)) + b)


def _recv_exact(sock, n: int) -> bytes:
    out = b""
    while len(out) < n:
        c = sock.recv(n - len(out))
        if not c:
            raise EOFError
        out += c
    return out


def _recv(sock):
    n = struct.unpack("<I", _recv_exact(sock, 4))[0]
    return json.loads(_recv_exact(sock, n))


class Proc:
    """Engine-side handle of one helper daemon."""

    def __init__(self, dev: int, cfg: dict, sets, fetch, stage: torch.Tensor):
        ar = arena()
        path = f"/tmp/tandem-helper-{os.getpid()}-{dev}.sock"
        if os.path.exists(path):
            os.unlink(path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(path)
        os.chmod(path, 0o600)
        srv.listen(1)
        log = open(f"/tmp/tandem-helper-{os.getpid()}-{dev}.log", "w")
        argv, env = _command(path, dev)
        self.p = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, env=env)
        srv.settimeout(600)
        self.sock, _ = srv.accept()
        srv.close()
        os.unlink(path)
        self.sock.settimeout(None)
        socket.send_fds(self.sock, [b"A"], [ar.fd])
        _send(self.sock, dict(cfg, dev=dev if dev < _CUDA_BASE else 0,
                              spec=ar.spec, sets=sets,
                              stage_rows=int(stage.shape[0])))
        while True:
            m = _recv(self.sock)
            if "fetch" in m:
                rows = fetch(m["fetch"], m["ids"])
                for k, r in enumerate(rows):
                    stage[k].copy_(r)
                _send(self.sock, {"n": len(rows)})
            elif "ready" in m:
                self.info = m
                break
            else:
                raise RuntimeError(f"helper daemon cuda:{dev}: {m}")
        self.dev = dev
        self.lock = threading.Lock()
        threading.Thread(target=self._watch, daemon=True).start()

    def request(self, obj) -> dict:
        """One command to the daemon and its reply (M3p dynamic cache)."""
        with self.lock:
            _send(self.sock, obj)
            return _recv(self.sock)

    def _watch(self) -> None:
        # the socket carries requests (M3p), so watch the process itself
        rc = self.p.wait()
        if os.getenv("VLLM_MOE_W2_HOMES", "0") == "1":
            # its experts exist nowhere else: no correct answer is possible
            logger.error("moe_w2 helper daemon %d exited (rc %s) and RAM has "
                         "no copy of its experts: stopping the server",
                         self.dev, rc)
            os._exit(1)
        logger.error("moe_w2 helper daemon cuda:%d exited (rc %s); its "
                     "routes will time out", self.dev, rc)


def start(dev: int, cfg: dict, sets, fetch, stage) -> Proc:
    return Proc(dev, cfg, sets, fetch, stage)


# ------------------------------------------------------------------ daemon
def _daemon(path: str) -> None:
    import types

    import numpy as np

    from vllm.model_executor.layers.quantization.utils import (
        moe_w2_cpu, moe_w2_helper)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(path)
    _msg, fds, _f, _a = socket.recv_fds(sock, 1, 1)
    fd = fds[0]
    cfg = _recv(sock)
    dev = int(cfg["dev"])
    torch.cuda.set_device(dev)
    blk, keep = {}, []
    for name, off, shape, dt in cfg["spec"]:
        n = 1
        for s in shape:
            n *= s
        dtype = getattr(torch, dt)
        size = max(_PAGE, -(-n * dtype.itemsize // _PAGE) * _PAGE)
        mm, t = _map(fd, off, size, tuple(shape), dtype)
        keep.append(mm)
        blk[name] = t
    g = int(cfg["g"])
    S = types.SimpleNamespace(x=blk["x"], ids=blk["ids"], w=blk["w"])
    stage = blk["stage"]

    def fetch(i, ids):
        _send(sock, {"fetch": i, "ids": ids})
        n = _recv(sock)["n"]
        return [stage[k] for k in range(n)]

    raw = (np.fromfile(os.environ["VLLM_MOE_W2_VQ"], dtype=np.uint8)
           if cfg["vq"] else None)
    hlp = moe_w2_helper.Helper(
        S, None, cfg["sb"], cfg["offs"][0], cfg["offs"][1], cfg["offs"][2],
        cfg["H"], cfg["I"], cfg["E"], cfg["kcap"], cfg["tcap"], cfg["lim"],
        sets=cfg["sets"], fetch=fetch, msk=blk["g_msk"], y=blk["g_y"][g],
        vq=raw, pool_rows=0, tier=cfg["tier"], y_peer=None, dev=dev)
    lib = moe_w2_cpu._build()
    n = len(cfg["sets"])
    ex = (ctypes.c_uint64 * len(hlp.execs))(*hlp.execs)
    bk = (ctypes.c_int * len(hlp.bucket_of))(*hlp.bucket_of)
    eng = lib.w2e_create_gpu(n, blk["g_hdr"][g].data_ptr(),
                             blk["g_glob"][g].data_ptr(), hlp.ctx,
                             hlp.stream.cuda_stream, ex, len(hlp.buckets), bk)
    if not eng:
        raise RuntimeError("helper daemon: w2e_create_gpu failed")
    _send(sock, {"ready": True, "kind": hlp.kind, "held": hlp._held(),
                 "graphs": len(hlp.graphs), "pid": os.getpid()})
    print(f"helper daemon cuda:{dev} ready: {hlp.kind}, {hlp._held()} "
          f"experts, {len(hlp.graphs)} graphs", flush=True)
    try:
        while sock.recv(1):
            pass
    except OSError:
        pass
    s = (ctypes.c_uint64 * 33)()
    lib.w2e_stats(eng, s)
    print(f"helper daemon cuda:{dev}: engine closed the socket after "
          f"{s[0]} layer jobs; exiting", flush=True)
    os._exit(0)     # skip CUDA teardown under the still-mapped arena


if __name__ == "__main__":
    _daemon(sys.argv[1])
