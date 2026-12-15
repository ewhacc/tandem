# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.8 PLE n-gram table read from the checkpoint files, not pinned RAM.

VLLM_TANDEM_ENGRAM_FILES=1 (the launcher's ENGRAM=files; cpu_offload, no DP):
the 47.7 GiB FP8 n-gram table (128 row shards over 33 files) is not loaded.
A host fetcher (ple_files.cpp) maps the shards and serves each step's rows
from the page cache, faulting cold pages in from disk, so a small-RAM box
keeps only the rows it uses in memory. Same protocol as the DeepSeek-V4.1
Engram fetcher (deepseek_v41/common/engram_files.py): the lookup (already an
eager side-stream prefetch) publishes its row ids to a pinned request block
and rings; the host copies the rows into a pinned landing block and acks; a
GPU wait kernel polls the ack, then the landing rows are copied out.
VLLM_TANDEM_ENGRAM_THREADS: fetcher pool size (default 8).
"""

import ctypes
import hashlib
import json
import os
import re
import struct
import subprocess

import torch
import triton
import triton.language as tl

from vllm.logger import init_logger
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

logger = init_logger(__name__)

_ON = os.getenv("VLLM_TANDEM_ENGRAM_FILES", "0") == "1"
_HDR = 16
_SPIN = 20_000_000      # ack polls before the GPU gives up (error counted)


def enabled() -> bool:
    return _ON


@triton.jit
def _publish_kernel(ids_ptr, req_addr, n, vstart, vend, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    v = tl.load(ids_ptr + i, mask=m, other=-1)
    v = tl.where((v >= vstart) & (v < vend), v, -1)     # this rank's rows only
    req = req_addr.to(tl.pointer_type(tl.int32))
    tl.store(req + i, v.to(tl.int32), mask=m)


@triton.jit
def _ring_kernel(seq_ptr, hdr_addr, n):
    s = tl.load(seq_ptr) + 1
    tl.store(seq_ptr, s)
    hd = hdr_addr.to(tl.pointer_type(tl.int32))
    tl.store(hd + 2, n)
    s = tl.inline_asm_elementwise("fence.sc.sys;\n\tmov.b32 $0, $1;", "=r,r",
                                  [s], dtype=tl.int32, is_pure=False, pack=1)
    tl.store(hd, s)


@triton.jit
def _wait_kernel(seq_ptr, hdr_addr, err_ptr, SPIN: tl.constexpr):
    s = tl.load(seq_ptr)
    ack = hdr_addr.to(tl.pointer_type(tl.int32)) + 1
    a = tl.load(ack, volatile=True)
    i = 0
    while (a != s) & (i < SPIN):
        a = tl.load(ack, volatile=True)
        i += 1
    if a != s:
        tl.atomic_add(err_ptr, 1)


def _shards(model: str, lid: int, dim: int):
    """[(file, data offset, rows)] of the layer's n-gram shards, in order."""
    with open(os.path.join(model, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]
    pat = re.compile(r"^(?!mtp\.).*layers\.%d\..*\.ngram_embedding\.shard_(\d+)\.weight$"
                     % lid)
    found = {}
    for k, fn in wm.items():
        m = pat.match(k)
        if m:
            found[int(m.group(1))] = (k, fn)
    if not found or sorted(found) != list(range(len(found))):
        raise ValueError(f"VLLM_TANDEM_ENGRAM_FILES: layer {lid}: n-gram shards "
                         f"missing or not contiguous ({len(found)} found)")
    headers: dict = {}
    out = []
    for i in range(len(found)):
        name, fn = found[i]
        path = os.path.join(model, fn)
        if path not in headers:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                headers[path] = (n, json.loads(f.read(n)))
        n, h = headers[path]
        meta = h[name]
        if meta["dtype"] != "F8_E4M3" or meta["shape"][1] != dim:
            raise ValueError(f"{name}: {meta['dtype']} {meta['shape']} "
                             f"(needs F8_E4M3 [rows, {dim}])")
        out.append((path, 8 + n + meta["data_offsets"][0], meta["shape"][0]))
    return out


def _build():
    src = os.path.join(os.path.dirname(__file__), "ple_files.cpp")
    tag = hashlib.sha256(open(src, "rb").read()).hexdigest()[:12]
    d = os.path.join(os.path.expanduser("~/.cache/vllm"), "ple_files")
    os.makedirs(d, exist_ok=True)
    so = os.path.join(d, f"ple_files-{tag}.so")
    if not os.path.exists(so):
        tmp = f"{so}.{os.getpid()}.tmp"
        subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-shared",
                        "-fPIC", "-o", tmp, src, "-lpthread"], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    lib.pf_create.restype = ctypes.c_void_p
    lib.pf_create.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                              ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                              ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
                              ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
    lib.pf_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    return lib


class PleFiles:
    """One table's fetcher (TP rank: its vocab range of the global rows)."""

    def __init__(self, prefix: str, dim: int, max_rows: int, vstart: int,
                 vend: int):
        from vllm.config import get_current_vllm_config
        m = re.search(r"layers\.(\d+)\.", prefix)
        if m is None:
            raise ValueError(f"VLLM_TANDEM_ENGRAM_FILES: no layer id in {prefix!r}")
        self.lid = int(m.group(1))
        model = get_current_vllm_config().model_config.model
        self.shards = _shards(model, self.lid, dim)
        # checkpoint shard i holds global rows [i * shard_rows, ...)
        shard_rows = self.shards[0][2]
        if (any(r != shard_rows for _, _, r in self.shards[:-1])
                or self.shards[-1][2] > shard_rows):
            raise ValueError("VLLM_TANDEM_ENGRAM_FILES: n-gram shards are not "
                             f"{shard_rows} rows each")
        self.dim, self.vstart, self.vend = dim, vstart, vend
        self.shard_rows = shard_rows
        self.max_rows = max_rows
        pin = dict(device="cpu", pin_memory=True)
        self.hdr = torch.zeros(_HDR, dtype=torch.int32, **pin)
        self.req = torch.full((max_rows,), -1, dtype=torch.int32, **pin)
        self.lv = torch.zeros(max_rows, dim, dtype=torch.uint8, **pin)
        self.lv_d = get_accelerator_view_from_cpu_tensor(self.lv)
        dev = torch.device("cuda", torch.accelerator.current_device_index())
        self.seq = torch.zeros(1, dtype=torch.int32, device=dev)
        self.err = torch.zeros(1, dtype=torch.int32, device=dev)
        self.lib = None
        self.fetch = None
        total = sum(r for _, _, r in self.shards)
        logger.info("PLE n-gram table (layer %d): %d rows read from %d shards "
                    "in the checkpoint files (%.1f GiB, not loaded)", self.lid,
                    total, len(self.shards), total * dim / 2**30)

    def _start(self) -> None:
        if self.fetch is not None:
            return
        self.lib = _build()
        files = sorted({p for p, _, _ in self.shards})
        fidx = {p: i for i, p in enumerate(files)}
        n = len(self.shards)
        self._paths = (ctypes.c_char_p * len(files))(*[p.encode() for p in files])
        sf = (ctypes.c_int32 * n)(*[fidx[p] for p, _, _ in self.shards])
        so = (ctypes.c_int64 * n)(*[o for _, o, _ in self.shards])
        sr = (ctypes.c_int64 * n)(*[r for _, _, r in self.shards])
        thr = int(os.getenv("VLLM_TANDEM_ENGRAM_THREADS", "8"))
        self.fetch = self.lib.pf_create(
            len(files), self._paths, n, sf, so, sr, self.shard_rows,
            self.hdr.data_ptr(), self.req.data_ptr(), self.lv.data_ptr(),
            self.dim, thr)
        if not self.fetch:
            raise RuntimeError("PLE file fetcher: mapping the shards failed")
        logger.info("PLE file fetcher started: %d shards in %d files, %d threads",
                    n, len(files), thr)

    def lookup(self, ids: torch.Tensor, output: torch.Tensor) -> None:
        """output[..., dim] (fp8) <- rows of the global ids (others: 0)."""
        self._start()
        flat = ids.reshape(-1)
        n = flat.numel()
        if n > self.max_rows:
            raise RuntimeError(f"PLE files: {n} rows > landing {self.max_rows}")
        if n:
            _publish_kernel[(triton.cdiv(n, 1024),)](
                flat, self.req.data_ptr(), n, self.vstart, self.vend, BLOCK=1024)
        _ring_kernel[(1,)](self.seq, self.hdr.data_ptr(), n)
        _wait_kernel[(1,)](self.seq, self.hdr.data_ptr(), self.err, SPIN=_SPIN)
        if n:
            output.view(-1, self.dim).view(torch.uint8).copy_(self.lv_d[:n])

    def kpi(self) -> str:
        if self.fetch is None:
            return ""
        s = (ctypes.c_uint64 * 4)()
        self.lib.pf_stats(self.fetch, s)
        req, rows, ns, mx = list(s)
        return (f"PLE files: {req} requests, {rows} rows, "
                f"{ns / max(req, 1) / 1e3:.0f} us/request (max {mx / 1e3:.0f}), "
                f"ack timeouts {int(self.err.item())}")
