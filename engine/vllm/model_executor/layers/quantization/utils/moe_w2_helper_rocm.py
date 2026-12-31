# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone helper daemon for full FP4 experts on a GPU the engine's own
build cannot drive (step M3 of docs/HELPER_PROCESS_DESIGN.md; first target
AMD V620 / gfx1030 under a ROCm torch). Imports torch, Triton and numpy
only - never vllm - so it runs from any torch venv:

    <rocm venv>/bin/python moe_w2_helper_rocm.py <socket>      (engine)
    <rocm venv>/bin/python moe_w2_helper_rocm.py --selftest ...  (alone)

Engine protocol: the same as moe_w2_helper_proc (M0). The engine
(VLLM_MOE_W2_HELPER_ROCM=<devs>, VLLM_MOE_W2_HELPER_PYTHON=<python>) sends
the memfd arena over a UNIX socket plus a JSON config: model dims, the
checkpoint dir, per layer key its transformer layer index and the expert
ids this device holds. The daemon reads those experts itself from the
checkpoint's MXFP4 tensors (w1/w3/w2 [N, K/2] u8 + UE8M0 scales [N, K/32];
nothing goes through the engine), captures one graph per (layer, token
bucket) and runs moe_w2_helper_launch.cpp's doorbell thread: the main GPU
rings glob = seq * 128 + key, the thread launches the graph for header
word 2 (T) and queues the ack (seq) to header word 1.

One graph: copies of the layer's x / ids / w / mask blocks, x -> fp16 with
the even k first, a route grouping kernel (one program: routes of this
device's experts -> slots of distinct experts, each with its token list),
w13 (gate + up rows of a slot's expert, SwiGLU with the model's clamp in
fp32 -> act fp16), w2 (-> per-route rows times the route weight), a
deterministic combine (y[t] = sum over k in order) and the y copy back.
e2m1 decodes exactly to fp16 by bit construction, the UE8M0 scale is
applied to the decoded weight (exact), products are fp16 and row sums
fp32 (fp4_gemv.py M2: 406 GB/s at one token per expert on a V620).
"""

import ctypes
import hashlib
import json
import mmap
import os
import socket
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import triton
import triton.language as tl

PAGE = 4096
HDR = 16
BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
_HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------- kernels
@triton.jit
def _e2m1_f16(v):
    """uint8 nibble (0..15) -> value * 2^-14 as fp16, exact: e2m1's bits are
    the low exponent bits and the top mantissa bit of fp16 (0.5 becomes a
    subnormal); _scale_f16 carries the 2^14."""
    v = v.to(tl.int16)
    bits = ((v & 7) << 9) | ((v & 8) << 12)
    return bits.to(tl.int16).to(tl.float16, bitcast=True)


@triton.jit
def _scale_f16(sc):
    """UE8M0 byte -> 2^(s-127+14) as fp16 (weights' scales stay in range)."""
    return ((sc.to(tl.int32) - 98) << 10).to(tl.int16).to(tl.float16,
                                                           bitcast=True)


@triton.jit
def _front_kernel(x_addr, ids_addr, w_addr, msk_addr, hmap_ptr, nl, n, E, kc,
                  H, ids_d, msk_d, xs_ptr, sexp_ptr, scnt_ptr, stok_ptr,
                  srt_ptr, wr_ptr, R: tl.constexpr, TB: tl.constexpr,
                  XB: tl.constexpr):
    """One launch for the graph front. The inputs are addresses: the shared
    blocks' device view of host memory (zero-copy, read volatile) or work
    buffers. Program 0 groups the routes: those of this device's experts
    (mask on, hmap row < nl) -> slots s = distinct experts in route order:
    sexp[s] (row, -1 past the last slot), scnt[s], stok/srt[s * TB + p]
    (token, route); wr[j] = the route's weight (0 when not ours); ids/mask
    copied for the combine. Programs 1.. convert x [T, H] bf16 to fp16
    with the even k first (xs)."""
    pid = tl.program_id(0)
    if pid > 0:
        nxb = tl.cdiv(H // 2, XB)
        t = (pid - 1) // nxb
        jx = ((pid - 1) % nxb) * XB + tl.arange(0, XB)
        mx = jx < H // 2
        xp = x_addr.to(tl.pointer_type(tl.bfloat16)) + t * H
        xe = tl.load(xp + 2 * jx, mask=mx, other=0.0, volatile=True)
        xo = tl.load(xp + 2 * jx + 1, mask=mx, other=0.0, volatile=True)
        tl.store(xs_ptr + t * H + jx, xe.to(tl.float16), mask=mx)
        tl.store(xs_ptr + t * H + H // 2 + jx, xo.to(tl.float16), mask=mx)
        return
    j = tl.arange(0, R)
    m = j < n
    ids = tl.load(ids_addr.to(tl.pointer_type(tl.int32)) + j, mask=m,
                  other=0, volatile=True)
    mk = tl.load(msk_addr.to(tl.pointer_type(tl.int32)) + j, mask=m, other=0,
                 volatile=True)
    wt = tl.load(w_addr.to(tl.pointer_type(tl.float32)) + j, mask=m,
                 other=0.0, volatile=True)
    tl.store(ids_d + j, ids, mask=m)
    tl.store(msk_d + j, mk, mask=m)
    e = tl.minimum(tl.maximum(ids, 0), E)
    on = m & (mk != 0)
    loc = tl.load(hmap_ptr + e, mask=m, other=0)
    act = on & (loc < nl)
    tl.store(wr_ptr + j, tl.where(act, wt, 0.0), mask=m)
    key = tl.where(act, loc, -1 - j)
    jr = j[:, None]
    jc = j[None, :]
    eq = key[:, None] == key[None, :]
    pos = tl.sum((eq & (jc < jr)).to(tl.int32), axis=1)
    first = act & (pos == 0)
    fidx = tl.min(tl.where(eq, jc, R), axis=1)
    slot = tl.sum((first[None, :] & (jc < fidx[:, None])).to(tl.int32), axis=1)
    tl.store(stok_ptr + slot * TB + pos, j // kc, mask=act)
    tl.store(srt_ptr + slot * TB + pos, j, mask=act)
    own = slot[None, :] == jr
    sexp = tl.sum(tl.where(own & first[None, :], loc[None, :] + 1, 0),
                  axis=1) - 1
    cnt = tl.sum((own & act[None, :]).to(tl.int32), axis=1)
    tl.store(sexp_ptr + j, sexp)
    tl.store(scnt_ptr + j, cnt)


@triton.jit
def _front2_kernel(x_addr, ids_addr, w_addr, msk_addr, hmap_ptr, nl, n, E, H,
                   ids_d, msk_d, xs_ptr, loc_ptr, wr_ptr, kc,
                   NR: tl.constexpr, RB: tl.constexpr, XB: tl.constexpr,
                   KR: tl.constexpr):
    """Large batches, first of two launches: programs 0..NR-1 copy RB routes
    each (ids, mask, weight) and store loc[j] = the route's row on this
    device, -1 when not ours; the others convert x like _front_kernel."""
    pid = tl.program_id(0)
    if pid >= NR:
        nxb = tl.cdiv(H // 2, XB)
        t = (pid - NR) // nxb
        # only tokens with a route here: the others' rows are never read
        q = tl.arange(0, KR)
        qm = q < kc
        qi = tl.load(ids_addr.to(tl.pointer_type(tl.int32)) + t * kc + q,
                     mask=qm, other=0, volatile=True)
        qk = tl.load(msk_addr.to(tl.pointer_type(tl.int32)) + t * kc + q,
                     mask=qm, other=0, volatile=True)
        ql = tl.load(hmap_ptr + tl.minimum(tl.maximum(qi, 0), E), mask=qm,
                     other=0)
        if tl.sum((qm & (qk != 0) & (ql < nl)).to(tl.int32), axis=0) == 0:
            return
        jx = ((pid - NR) % nxb) * XB + tl.arange(0, XB)
        mx = jx < H // 2
        xp = x_addr.to(tl.pointer_type(tl.bfloat16)) + t * H
        xe = tl.load(xp + 2 * jx, mask=mx, other=0.0, volatile=True)
        xo = tl.load(xp + 2 * jx + 1, mask=mx, other=0.0, volatile=True)
        tl.store(xs_ptr + t * H + jx, xe.to(tl.float16), mask=mx)
        tl.store(xs_ptr + t * H + H // 2 + jx, xo.to(tl.float16), mask=mx)
        return
    j = pid * RB + tl.arange(0, RB)
    m = j < n
    ids = tl.load(ids_addr.to(tl.pointer_type(tl.int32)) + j, mask=m,
                  other=0, volatile=True)
    mk = tl.load(msk_addr.to(tl.pointer_type(tl.int32)) + j, mask=m, other=0,
                 volatile=True)
    wt = tl.load(w_addr.to(tl.pointer_type(tl.float32)) + j, mask=m,
                 other=0.0, volatile=True)
    tl.store(ids_d + j, ids, mask=m)
    tl.store(msk_d + j, mk, mask=m)
    e = tl.minimum(tl.maximum(ids, 0), E)
    loc = tl.load(hmap_ptr + e, mask=m, other=0)
    act = m & (mk != 0) & (loc < nl)
    tl.store(wr_ptr + j, tl.where(act, wt, 0.0), mask=m)
    tl.store(loc_ptr + j, tl.where(act, loc, -1), mask=m)


@triton.jit
def _group_kernel(loc_ptr, n, kc, sexp_ptr, scnt_ptr, stok_ptr, srt_ptr,
                  RB: tl.constexpr, TB: tl.constexpr):
    """Second launch, one program per device row s: slot s = row s, its
    routes in order (stok / srt), scnt[s]; sexp[s] = s, -1 with no route."""
    s = tl.program_id(0)
    cnt = 0
    for a in range(0, n, RB):
        j = a + tl.arange(0, RB)
        act = tl.load(loc_ptr + j, mask=j < n, other=-1) == s
        pos = cnt + tl.cumsum(act.to(tl.int32), axis=0) - 1
        tl.store(stok_ptr + s * TB + pos, j // kc, mask=act)
        tl.store(srt_ptr + s * TB + pos, j, mask=act)
        cnt += tl.sum(act.to(tl.int32), axis=0)
    tl.store(scnt_ptr + s, cnt)
    tl.store(sexp_ptr + s, tl.where(cnt > 0, s, -1))


@triton.jit
def _w13_kernel(xs_ptr, w_ptr, s_ptr, sexp_ptr, scnt_ptr, stok_ptr, act_ptr,
                H, I, lim, TB: tl.constexpr, TC: tl.constexpr, BN: tl.constexpr,
                CH: tl.constexpr, LIM: tl.constexpr):
    """Slot s, rows [pn*BN, +BN) of gate (w1) and up (w3): fp32 sums over
    the slot's tokens, SwiGLU (gate <= lim, |up| <= lim), act fp16 stored
    with the even k first (w2's x layout)."""
    pn = tl.program_id(0)
    s = tl.program_id(1)
    e = tl.load(sexp_ptr + s)
    if e < 0:
        return
    cnt = tl.load(scnt_ptr + s)
    rn = pn * BN + tl.arange(0, BN)
    rt = tl.arange(0, TC)
    rc = tl.arange(0, CH)
    nb = H // 2
    G = H // 32
    wg = w_ptr + e.to(tl.int64) * (2 * I * nb) + rn[:, None] * nb
    wu = wg + I * nb
    sg = s_ptr + e.to(tl.int64) * (2 * I * G) + rn[:, None] * G
    su = sg + I * G
    p = rn // 2 + (rn % 2) * (I // 2)
    for q in range(0, cnt, TC):     # TC tokens per pass over the weights
        accg = tl.zeros((TC, BN), dtype=tl.float32)
        accu = tl.zeros((TC, BN), dtype=tl.float32)
        for c in range(nb // CH):
            o = c * CH + rc[None, :]
            bg = tl.load(wg + o)
            bu = tl.load(wu + o)
            fg = _scale_f16(tl.load(sg + o // 16))
            fu = _scale_f16(tl.load(su + o // 16))
            lg = _e2m1_f16(bg & 15) * fg
            hg = _e2m1_f16(bg >> 4) * fg
            lu = _e2m1_f16(bu & 15) * fu
            hu = _e2m1_f16(bu >> 4) * fu
            for t in range(q, tl.minimum(cnt, q + TC)):
                tok = tl.load(stok_ptr + s * TB + t)
                xb = xs_ptr + tok * H + c * CH + rc
                xe = tl.load(xb)[None, :]
                xo = tl.load(xb + nb)[None, :]
                rg = tl.sum((lg * xe + hg * xo).to(tl.float32), axis=1)
                ru = tl.sum((lu * xe + hu * xo).to(tl.float32), axis=1)
                sel = (rt == t - q)[:, None]
                accg += tl.where(sel, rg[None, :], 0.0)
                accu += tl.where(sel, ru[None, :], 0.0)
        if LIM:
            accg = tl.minimum(accg, lim)
            accu = tl.minimum(tl.maximum(accu, -lim), lim)
        a = accg / (1.0 + tl.exp(-accg)) * accu
        tl.store(act_ptr + (s * TB + q + rt)[:, None] * I + p[None, :],
                 a.to(tl.float16), mask=(q + rt < cnt)[:, None])


@triton.jit
def _w2_kernel(act_ptr, w_ptr, s_ptr, sexp_ptr, scnt_ptr, srt_ptr, wr_ptr,
               c2_ptr, H, I, TB: tl.constexpr, TC: tl.constexpr, BN: tl.constexpr,
               CH: tl.constexpr):
    """Slot s, rows [pn*BN, +BN) of w2 over the slot's act rows; c2[route]
    = row sums times the route weight (fp32)."""
    pn = tl.program_id(0)
    s = tl.program_id(1)
    e = tl.load(sexp_ptr + s)
    if e < 0:
        return
    cnt = tl.load(scnt_ptr + s)
    rn = pn * BN + tl.arange(0, BN)
    rt = tl.arange(0, TC)
    rc = tl.arange(0, CH)
    nb = I // 2
    G = I // 32
    wb = w_ptr + e.to(tl.int64) * (H * nb) + rn[:, None] * nb
    sb = s_ptr + e.to(tl.int64) * (H * G) + rn[:, None] * G
    for q in range(0, cnt, TC):     # TC tokens per pass over the weights
        acc = tl.zeros((TC, BN), dtype=tl.float32)
        for c in range(nb // CH):
            o = c * CH + rc[None, :]
            b = tl.load(wb + o)
            f = _scale_f16(tl.load(sb + o // 16))
            lo = _e2m1_f16(b & 15) * f
            hi = _e2m1_f16(b >> 4) * f
            for t in range(q, tl.minimum(cnt, q + TC)):
                ab = act_ptr + (s * TB + t) * I + c * CH + rc
                xe = tl.load(ab)[None, :]
                xo = tl.load(ab + nb)[None, :]
                r = tl.sum((lo * xe + hi * xo).to(tl.float32), axis=1)
                acc += tl.where((rt == t - q)[:, None], r[None, :], 0.0)
        tm = q + rt < cnt
        route = tl.load(srt_ptr + s * TB + q + rt, mask=tm, other=0)
        wt = tl.load(wr_ptr + route, mask=tm, other=0.0)
        tl.store(c2_ptr + route[:, None] * H + rn[None, :], acc * wt[:, None],
                 mask=tm[:, None])


@triton.jit
def _combine_kernel(c2_ptr, ids_ptr, msk_ptr, hmap_ptr, nl, E, y_addr, H,
                    KC: tl.constexpr, BLOCK: tl.constexpr,
                    SKIP: tl.constexpr, F16: tl.constexpr):
    """y[t] = sum over k in order of this device's routes' c2 rows (fp32,
    deterministic); 0 for a token with none. y_addr: a work buffer or the
    shared y block's device view (zero-copy). F16: stored as fp16."""
    t = tl.program_id(0)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    hm = h < H
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    if SKIP:
        q = t * KC + tl.arange(0, KC)
        qe = tl.minimum(tl.maximum(tl.load(ids_ptr + q), 0), E)
        qo = (tl.load(msk_ptr + q) != 0) & (tl.load(hmap_ptr + qe) < nl)
        if tl.sum(qo.to(tl.int32), axis=0) == 0:
            return
    for k in tl.static_range(KC):
        j = t * KC + k
        e = tl.minimum(tl.maximum(tl.load(ids_ptr + j), 0), E)
        ok = (tl.load(msk_ptr + j) != 0) & (tl.load(hmap_ptr + e) < nl)
        acc += tl.load(c2_ptr + j * H + h, mask=hm & ok, other=0.0)
    if F16:
        tl.store(y_addr.to(tl.pointer_type(tl.float16)) + t * H + h,
                 acc.to(tl.float16), mask=hm)
    else:
        tl.store(y_addr.to(tl.pointer_type(tl.float32)) + t * H + h, acc,
                 mask=hm)


@triton.jit
def _ack_kernel(glob_addr, ack_addr):
    """Graph self-ack (ack mode 1): header word 1 = the doorbell's seq."""
    g = glob_addr.to(tl.pointer_type(tl.int64))
    a = ack_addr.to(tl.pointer_type(tl.int32))
    v = tl.load(g, volatile=True)
    tl.store(a, (v >> 7).to(tl.int32))


# ----------------------------------------------------------- shared memory
class Host:
    """Host registration (portable | mapped) and device addresses."""

    def __init__(self):
        self.hip = torch.version.hip is not None
        if self.hip:
            self.lib = ctypes.CDLL("libamdhip64.so")
            self.lib.hipHostRegister.argtypes = (
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint)
            self.lib.hipHostGetDevicePointer.argtypes = (
                ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                ctypes.c_uint)

    def register(self, ptr: int, size: int) -> None:
        if self.hip:
            rc = self.lib.hipHostRegister(ptr, size, 1 | 2)
        else:
            rc = int(torch.cuda.cudart().cudaHostRegister(ptr, size, 1 | 2))
        if rc != 0:
            raise RuntimeError(f"host register failed ({rc})")

    def dev_ptr(self, ptr: int) -> int:
        if not self.hip:
            return ptr
        d = ctypes.c_void_p()
        rc = self.lib.hipHostGetDevicePointer(ctypes.byref(d), ptr, 0)
        if rc != 0:
            raise RuntimeError(f"hipHostGetDevicePointer failed ({rc})")
        return d.value


def _map(host: Host, fd: int, off: int, shape, dtype):
    n = 1
    for s in shape:
        n *= s
    size = max(PAGE, -(-n * dtype.itemsize // PAGE) * PAGE)
    mm = mmap.mmap(fd, size, mmap.MAP_SHARED,
                   mmap.PROT_READ | mmap.PROT_WRITE, offset=off)
    t = torch.frombuffer(mm, dtype=dtype, count=n).view(shape)
    host.register(t.data_ptr(), size)
    return mm, t


def _send(sock, obj) -> None:
    b = json.dumps(obj).encode()
    sock.sendall(struct.pack("<I", len(b)) + b)


def _recv(sock):
    def exact(n):
        out = b""
        while len(out) < n:
            c = sock.recv(n - len(out))
            if not c:
                raise EOFError
            out += c
        return out
    return json.loads(exact(struct.unpack("<I", exact(4))[0]))


def _launcher():
    src = os.path.join(_HERE, "moe_w2_helper_launch.cpp")
    tag = hashlib.sha256(open(src, "rb").read()).hexdigest()[:12]
    d = os.path.join(os.path.expanduser("~/.cache/vllm"), "moe_w2_cpu")
    os.makedirs(d, exist_ok=True)
    so = os.path.join(d, f"moe_w2_helper_launch-{tag}.so")
    if not os.path.exists(so):
        tmp = f"{so}.{os.getpid()}.tmp"
        subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", "-o",
                        tmp, src, "-ldl", "-lpthread"], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    lib.hl_create.restype = ctypes.c_void_p
    lib.hl_create.argtypes = (
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int)
    lib.hl_stats.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64))
    return lib


# -------------------------------------------------------------- checkpoint
class Ckpt:
    """Raw tensors of a safetensors checkpoint (no safetensors package)."""

    def __init__(self, d: str):
        self.d = d
        with open(os.path.join(d, "model.safetensors.index.json")) as f:
            self.map = json.load(f)["weight_map"]
        self.files = {}

    def get(self, name: str) -> np.ndarray:
        fn = self.map[name]
        if fn not in self.files:
            p = os.path.join(self.d, fn)
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            self.files[fn] = (8 + n, h, np.memmap(p, dtype=np.uint8, mode="r"))
        base, h, mm = self.files[fn]
        a, b = h[name]["data_offsets"]
        return mm[base + a:base + b].reshape(h[name]["shape"])


class Layer:
    """One layer's experts held on this device, checkpoint MXFP4 layout."""

    def __init__(self, ck: Ckpt, lidx: int, ids, H: int, I: int, E: int, dev,
                 alias=(), noop=False, tp=(1, 0)):
        n = len(ids)
        self.nl = n
        m = max(n, 1)
        u8 = dict(dtype=torch.uint8, device=dev)
        self.w13 = torch.empty((m, 2 * I, H // 2), **u8)
        self.s13 = torch.empty((m, 2 * I, H // 32), **u8)
        self.w2 = torch.empty((m, H, I // 2), **u8)
        self.s2 = torch.empty((m, H, I // 32), **u8)
        self.ck, self.lidx, self.I = ck, lidx, I
        self.tp = tp        # plain TP: rank r's 1/w slice of I (I = slice)
        for r, e in enumerate(ids):
            self.fill(r, e)
        hm = torch.full((E + 1,), n, dtype=torch.int32)
        if n:
            hm[torch.tensor(ids, dtype=torch.long)] = torch.arange(
                n, dtype=torch.int32)
            if alias:
                # FAKE=alias (speed only): stand-in rows for these experts
                hm[torch.tensor(alias, dtype=torch.long)] = (
                    torch.arange(len(alias), dtype=torch.int32) % n)
        if noop:
            hm.fill_(n)  # FAKE=noop (speed only): nothing is computed
        self.hmap, self.hmap_h = hm.to(dev), hm

    def fill(self, r: int, e: int) -> int:
        """Copy expert e from the checkpoint into row r -> bytes copied."""
        I = self.I
        b = f"layers.{self.lidx}.ffn.experts.{e}."
        nb = 0
        for dst, nm in ((self.w13[r, :I], "w1.weight"),
                        (self.w13[r, I:], "w3.weight"),
                        (self.s13[r, :I], "w1.scale"),
                        (self.s13[r, I:], "w3.scale"),
                        (self.w2[r], "w2.weight"), (self.s2[r], "w2.scale")):
            a = self.ck.get(b + nm)
            w, r = self.tp
            if w > 1:       # w1/w3 rows, w2 columns (packed: 2 per byte)
                if nm[:2] == "w2":
                    c = a.shape[1] // w
                    a = a[:, r * c:(r + 1) * c]
                else:
                    a = a[r * I:(r + 1) * I]
            assert tuple(a.shape) == tuple(dst.shape), (b + nm, a.shape)
            dst.copy_(torch.from_numpy(np.array(a)))
            nb += a.size
        return nb


class Runner:
    """Work buffers + the per-(layer, bucket) forward and its graphs."""

    def __init__(self, H, I, E, kc, tcap, lim, dev, skip=False,
                 ydt=torch.float32):
        self.H, self.I, self.E, self.kc, self.tcap = H, I, E, kc, tcap
        self.lim = lim
        self.dev = dev
        R = tcap * kc
        tb = triton.next_power_of_2(tcap)
        i32 = dict(dtype=torch.int32, device=dev)
        self.ids = torch.zeros(R, **i32)
        self.msk = torch.zeros(R, **i32)
        self.w = torch.zeros(R, dtype=torch.float32, device=dev)
        self.ids_d = torch.zeros(R, **i32)
        self.msk_d = torch.zeros(R, **i32)
        self.wr = torch.zeros(R, dtype=torch.float32, device=dev)
        self.loc = torch.full((R,), -1, **i32)
        # smallest T of the two-launch front (_front2 + _group: linear in the
        # routes; _front_kernel compares all pairs in one program)
        self.front2_t = int(os.getenv("HELPER_FRONT2_T", "8"))
        self.xd = torch.zeros((tcap, H), dtype=torch.bfloat16, device=dev)
        self.xs = torch.zeros((tcap, H), dtype=torch.float16, device=dev)
        self.sexp = torch.full((R,), -1, **i32)
        self.scnt = torch.zeros(R, **i32)
        self.stok = torch.zeros(R * tb, **i32)
        self.srt = torch.zeros(R * tb, **i32)
        self.act = torch.zeros((R * tb, I), dtype=torch.float16, device=dev)
        self.c2 = torch.zeros((R, H), dtype=torch.float32, device=dev)
        self.yd = torch.zeros((tcap, H), dtype=ydt, device=dev)
        # tiles (rows per program, bytes per row per step), V620 sweep with
        # a cold cache (12-31): w13 8/512; w2 16/128 for one token, 32/128
        # above. HELPER_TILES=bn13,ch13,bn2,ch2 overrides. The byte steps
        # must divide the row (w2 with 2 main GPUs: 576 bytes), see _step.
        ov = os.getenv("HELPER_TILES", "")
        self.tiles = tuple(int(v) for v in ov.split(",")) if ov else None
        self.tc = int(os.getenv("HELPER_TC", "8"))
        # True: y rows of tokens without a route here are not written (the
        # engine's add has the per-token card mask and never reads them)
        self.skip = skip
        self.buckets = [b for b in BUCKETS if b <= tcap]
        if self.buckets[-1] != tcap:
            self.buckets.append(tcap)

    @staticmethod
    def _step(nb: int, ch: int) -> int:
        """Largest power of two <= ch that divides a row of nb bytes."""
        while nb % ch:
            ch //= 2
        return ch

    def forward(self, L: Layer, T: int, src=None, y_out=None, ack=None,
                zc=None, ev=None, upto=4):
        """src: (x [T, H] bf16, ids, w, msk [T * kc]) host tensors copied in
        (None: the work buffers already hold them); y_out: host y [T, H] ydt
        copied back; zc: (x, ids, w, msk, y) device addresses of the shared
        blocks read / written in place instead (no copies); ack: (glob, ack
        word) device addresses for the graph's own ack."""
        H, I, kc = self.H, self.I, self.kc
        n = T * kc
        if zc is None and src is not None:
            x, ids, w, msk = src
            self.xd[:T].copy_(x, non_blocking=True)
            self.ids[:n].copy_(ids, non_blocking=True)
            self.w[:n].copy_(w, non_blocking=True)
            self.msk[:n].copy_(msk, non_blocking=True)
        if zc is None:
            zc = (self.xd.data_ptr(), self.ids.data_ptr(), self.w.data_ptr(),
                  self.msk.data_ptr(), None)
        tb = triton.next_power_of_2(T)
        R = triton.next_power_of_2(n)
        XB = 1024
        if ev:
            ev[0].record()
        # slot = device row needs a slot per row: rows <= routes
        if T >= self.front2_t and 0 < L.nl <= n:
            NR = triton.cdiv(n, 64)
            _front2_kernel[(NR + T * triton.cdiv(H // 2, XB),)](
                zc[0], zc[1], zc[2], zc[3], L.hmap, L.nl, n, self.E, H,
                self.ids_d, self.msk_d, self.xs, self.loc, self.wr, kc,
                NR=NR, RB=64, XB=XB, KR=triton.next_power_of_2(kc))
            _group_kernel[(L.nl,)](
                self.loc, n, kc, self.sexp, self.scnt, self.stok, self.srt,
                RB=256, TB=tb)
        else:
            _front_kernel[(1 + T * triton.cdiv(H // 2, XB),)](
                zc[0], zc[1], zc[2], zc[3], L.hmap, L.nl, n, self.E, kc, H,
                self.ids_d, self.msk_d, self.xs, self.sexp, self.scnt, self.stok,
                self.srt, self.wr, R=R, TB=tb, XB=XB,
                num_warps=8 if R >= 128 else 4)
        if ev:
            ev[1].record()
        if upto < 1:
            return None
        S = max(1, min(n, L.nl))
        tl_ = self.tiles or ((8, 512, 16, 128) if T == 1 else (8, 512, 32, 128))
        bn, ch = tl_[0], self._step(H // 2, tl_[1])
        _w13_kernel[(I // bn, S)](
            self.xs, L.w13, L.s13, self.sexp, self.scnt, self.stok, self.act,
            H, I, float(self.lim or 0.0), TB=tb, TC=min(tb, self.tc), BN=bn, CH=ch,
            LIM=self.lim is not None)
        if ev:
            ev[2].record()
        if upto < 2:
            return None
        bn, ch = tl_[2], self._step(I // 2, tl_[3])
        _w2_kernel[(H // bn, S)](
            self.act, L.w2, L.s2, self.sexp, self.scnt, self.srt, self.wr,
            self.c2, H, I, TB=tb, TC=min(tb, self.tc), BN=bn, CH=ch)
        if ev:
            ev[3].record()
        if upto < 3:
            return None
        ya = zc[4] if zc[4] is not None else self.yd.data_ptr()
        _combine_kernel[(T, triton.cdiv(H, 1024))](
            self.c2, self.ids_d, self.msk_d, L.hmap, L.nl, self.E, ya, H,
            KC=kc, BLOCK=1024, SKIP=self.skip,
            F16=self.yd.dtype == torch.float16)
        if ev:
            ev[4].record()
        if zc[4] is None and y_out is not None:
            y_out.copy_(self.yd[:T], non_blocking=True)
        if ack is not None:
            _ack_kernel[(1,)](ack[0], ack[1])
        return self.yd[:T]


def capture(run: Runner, layers, srcs, ys, acks, stream, zcs=None):
    """Graphs [key * nb + bucket] (eager warm-up of every bucket first)."""
    zcs = zcs or (lambda i: None)
    with torch.cuda.stream(stream):
        for T in run.buckets:
            run.forward(layers[0], T, srcs(0, T), ys(0, T), acks(0), zcs(0))
    torch.cuda.synchronize(run.dev)
    pool = torch.cuda.graph_pool_handle()
    graphs = []
    for i, L in enumerate(layers):
        for T in run.buckets:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool, stream=stream):
                run.forward(L, T, srcs(i, T), ys(i, T), acks(i), zcs(i))
            graphs.append(g)
    torch.cuda.synchronize(run.dev)
    return graphs


# ------------------------------------------------- prompts (HELPER_PF)
@triton.jit
def _deq_kernel(w_ptr, s_ptr, o_ptr, K, N, BN: tl.constexpr,
                CH: tl.constexpr, F16: tl.constexpr):
    """MXFP4 [N, K/2] u8 + scales [N, K/32] -> fp32 / fp16 TRANSPOSED [K, N], even k
    first (rocBLAS x @ Wt: w2 0.23 ms at 128 tokens, x @ W.t() 0.70)."""
    nb = K // 2
    r = (tl.program_id(0) * BN + tl.arange(0, BN))[:, None]
    c = (tl.program_id(1) * CH + tl.arange(0, CH))[None, :]
    b = tl.load(w_ptr + r * nb + c)
    f = _scale_f16(tl.load(s_ptr + r * (K // 32) + c // 16))
    lo = _e2m1_f16(b & 15) * f
    hi = _e2m1_f16(b >> 4) * f
    if not F16:
        lo = lo.to(tl.float32)
        hi = hi.to(tl.float32)
    tl.store(o_ptr + c * N + r, lo)
    tl.store(o_ptr + (nb + c) * N + r, hi)


@triton.jit
def _swiglu_kernel(h_ptr, a_ptr, n, I, lim, BN: tl.constexpr,
                   LIM: tl.constexpr, F16: tl.constexpr):
    """h [n, 2I] (gate, up) -> a [n, I] = silu(gate) * up, even k first."""
    t = tl.program_id(0)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    m = c < I
    g = tl.load(h_ptr + t * 2 * I + c, mask=m, other=0.0).to(tl.float32)
    u = tl.load(h_ptr + t * 2 * I + I + c, mask=m, other=0.0).to(tl.float32)
    if LIM:
        g = tl.minimum(g, lim)
        u = tl.minimum(tl.maximum(u, -lim), lim)
    a = g / (1.0 + tl.exp(-g)) * u
    p = t * I + c // 2 + (c % 2) * (I // 2)
    if F16:
        tl.store(a_ptr + p, a.to(tl.float16), mask=m)
    else:
        tl.store(a_ptr + p, a, mask=m)


@triton.jit
def _addrows_kernel(c_ptr, ti_ptr, wt_ptr, y_ptr, n, H, BN: tl.constexpr):
    """y[ti[t]] += wt[t] * c[t] (fp32; the t rows of one expert differ)."""
    t = tl.program_id(0)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    m = c < H
    yp = y_ptr + tl.load(ti_ptr + t) * H + c
    v = tl.load(c_ptr + t * H + c, mask=m, other=0.0).to(tl.float32)
    tl.store(yp, tl.load(yp, mask=m, other=0.0) + v * tl.load(wt_ptr + t),
             mask=m)


@triton.jit
def _xrows_kernel(x_addr, tok_ptr, o_ptr, m, H, XB: tl.constexpr,
                  F16: tl.constexpr):
    """o[i] = x[tok[i]] as fp32 / fp16, even k first; x (bf16) may be a shared host
    block's device address: only the rows this card needs cross its link."""
    x_ptr = x_addr.to(tl.pointer_type(tl.bfloat16))
    i = tl.program_id(0)
    c = tl.program_id(1) * XB + tl.arange(0, XB)
    cm = c < H // 2
    row = tl.load(tok_ptr + i).to(tl.int64) * H
    xe = tl.load(x_ptr + row + 2 * c, mask=cm, other=0.0)
    xo = tl.load(x_ptr + row + 2 * c + 1, mask=cm, other=0.0)
    xe = xe.to(tl.float32)
    xo = xo.to(tl.float32)
    if F16:
        xe = xe.to(tl.float16)
        xo = xo.to(tl.float16)
    tl.store(o_ptr + i * H + c, xe, mask=cm)
    tl.store(o_ptr + i * H + H // 2 + c, xo, mask=cm)


class Prefill:
    """A prompt chunk's routes of this card's experts: many tokens per
    expert, so the expert is unpacked to fp32 and multiplied by the BLAS
    (V620: 16-18 TFLOP/s from 128 tokens; the decode kernels are GEMVs)."""

    def __init__(self, H, I, E, lim, dev, f16=None):
        self.H, self.I, self.E, self.lim, self.dev = H, I, E, lim, dev
        self.f16 = (os.getenv("HELPER_PF_F16", "1") == "1" if f16 is None
                    else f16)
        self.dt = torch.float16 if self.f16 else torch.float32
        self.w13 = torch.empty((H, 2 * I), dtype=self.dt, device=dev)
        self.w2 = torch.empty((I, H), dtype=self.dt, device=dev)
        # fixed work area (a card full of experts must not allocate while it
        # serves): M token rows per block, N tokens of one expert per multiply
        self.M, self.N = 6144, 2048
        kw = dict(dtype=self.dt, device=dev)
        self.xg = torch.empty((self.M, H), **kw)
        self.y = torch.empty((self.M, H), dtype=torch.float32, device=dev)
        self.xb = torch.empty((self.N, H), **kw)
        self.hb = torch.empty((self.N, 2 * I), **kw)
        self.ab = torch.empty((self.N, I), **kw)
        self.cb = torch.empty((self.N, H), **kw)

    def _deq(self, w, s, o):
        BN, CH = 16, 32
        K, n = o.shape
        _deq_kernel[(triton.cdiv(n, BN), triton.cdiv(K // 2, CH))](
            w, s, o, K, n, BN=BN, CH=CH, F16=self.f16)

    def forward(self, L, x_addr, ids, w, own, k, out):
        """ids / w [T * k] and own [E] (nonzero: the helpers' experts in this
        call) on this device; out(a, b, tokens, y fp32) gets the result rows
        [a, b), tokens ascending -> number of rows."""
        H, I, dev = self.H, self.I, self.dev
        e = ids.long().clamp(0, self.E - 1)
        loc = torch.where((own[e] != 0) & (ids >= 0), L.hmap[e], L.nl)
        r = (loc < L.nl).nonzero().flatten()
        if r.numel() == 0:
            return 0
        ls, o = torch.sort(loc[r], stable=True)
        r = r[o]
        ut, inv = torch.unique(r // k, return_inverse=True)
        wt = w[r].float()
        ls = ls.long()
        m = ut.numel()
        for t0 in range(0, m, self.M):
            t1 = min(t0 + self.M, m)
            if m <= self.M:
                self._block(L, x_addr, ut, inv, wt, ls)
            else:
                q = ((inv >= t0) & (inv < t1)).nonzero().flatten()
                self._block(L, x_addr, ut[t0:t1], inv[q] - t0, wt[q], ls[q])
            out(t0, t1, ut[t0:t1], self.y[:t1 - t0])
        return m

    def _block(self, L, x_addr, ut, inv, wt, ls):
        """y[:m] = the sums for tokens ut; inv / wt / ls: per route (sorted
        by expert) its row, weight and expert slot."""
        H, I, m = self.H, self.I, ut.numel()
        cnt = torch.bincount(ls, minlength=L.nl).tolist()
        XB = 256
        _xrows_kernel[(m, triton.cdiv(H // 2, XB))](
            x_addr, ut, self.xg, m, H, XB=XB, F16=self.f16)
        self.y[:m].zero_()
        a = 0
        for s, c in enumerate(cnt):
            if not c:
                continue
            self._deq(L.w13[s], L.s13[s], self.w13)
            self._deq(L.w2[s], L.s2[s], self.w2)
            for b in range(a, a + c, self.N):
                n = min(self.N, a + c - b)
                ti = inv[b:b + n]
                torch.index_select(self.xg, 0, ti, out=self.xb[:n])
                torch.mm(self.xb[:n], self.w13, out=self.hb[:n])
                _swiglu_kernel[(n, triton.cdiv(I, 256))](
                    self.hb, self.ab, n, I, float(self.lim or 0.0), BN=256,
                    LIM=self.lim is not None, F16=self.f16)
                torch.mm(self.ab[:n], self.w2, out=self.cb[:n])
                _addrows_kernel[(n, triton.cdiv(H, 512))](
                    self.cb, ti, wt[b:b + n], self.y, n, H, BN=512)
            a += c


# ------------------------------------------------------------------ daemon
def _daemon(path: str) -> None:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(path)
    _m, fds, _f, _a = socket.recv_fds(sock, 1, 1)
    cfg = _recv(sock)
    dev_i = int(cfg["dev"])
    diag = os.getenv("HELPER_DIAG", "")

    def idle(held, what):
        _send(sock, {"ready": True, "kind": f"DIAG {what}", "held": held,
                     "graphs": 0, "pid": os.getpid(), "load_s": 0})
        print(f"helper daemon dev {dev_i}: DIAG {what}, {held} experts, idle",
              flush=True)
        try:
            while sock.recv(1):
                pass
        except OSError:
            pass
        os._exit(0)

    # nohip: no HIP at all (engine side of ROCm mode alone); ctx: a HIP
    # context and one small allocation, no experts
    if diag == "nohip":
        idle(sum(len(x) for x in cfg["sets"]), diag)
    torch.cuda.set_device(dev_i)
    dev = torch.device("cuda", dev_i)
    if diag == "ctx":
        _keep = torch.zeros(1 << 20, device=dev)
        torch.cuda.synchronize(dev)
        idle(sum(len(x) for x in cfg["sets"]), diag)
    host = Host()
    need = {"x", "ids", "w", "g_msk", "g_hdr", "g_glob", "g_y",
            "pf_x", "pf_ids", "pf_w", "pf_own", "pf_tok", "pf_y", "rb",
            "wb"}
    # HELPER_DIAG (b1 cost study, the engine must never ring): noreg = experts
    # only (no host registration, graphs or doorbell thread); regonly = also
    # register the shared pages
    if diag == "noreg":
        host.register = lambda ptr, size: None
    # reg=a,b: register only the named blocks (then idle like regonly)
    only = set(diag[4:].split(",")) if diag.startswith("reg=") else None
    reg0 = host.register
    blk, keep = {}, []
    for name, off, shape, dt in cfg["spec"]:
        if name not in need:
            continue
        if only is not None:
            host.register = reg0 if name in only else (lambda p, s: None)
        mm, t = _map(host, fds[0], off, tuple(shape), getattr(torch, dt))
        keep.append(mm)
        blk[name] = t
    g = int(cfg["g"])
    H, I, E = int(cfg["H"]), int(cfg["I"]), int(cfg["E"])
    kc, tcap = int(cfg["kcap"]), int(cfg["tcap"])
    hdr, glob, y = blk["g_hdr"][g], blk["g_glob"][g], blk["g_y"][g]
    ack_mode = int(cfg.get("ack", 1))
    # zero-copy: the graph's kernels read x / routes and write y in the shared
    # blocks themselves (device views of the registered host pages)
    # -1 (default, M3u): zero-copy on ROCm only; NVIDIA reads of host memory
    # from kernels cost ~1 us each (front kernel 130-257 us vs 30 us from
    # device memory, PRO 6000 Gen5), so there the graph copies in and out
    zcv = int(cfg.get("zc", -1))
    zc = host.hip if zcv < 0 else zcv == 1
    names = ("x", "ids", "w", "g_msk", "g_y")
    yoff = y.data_ptr() - blk["g_y"].data_ptr()
    if diag:        # diag daemons never run kernels (blocks may be unregistered)
        base = [0] * len(names)
    else:
        base = [host.dev_ptr(blk[nm].data_ptr()) + (yoff if nm == "g_y" else 0)
                for nm in names]
    stride = [blk[nm][0].numel() * blk[nm].element_size() for nm in names[:4]]
    stride.append(y[0].numel() * y.element_size())
    t0 = time.time()
    ck = Ckpt(cfg["ckpt"])
    al = cfg.get("alias") or [[] for _ in cfg["sets"]]
    layers = [Layer(ck, int(li), ids, H, I, E, dev, alias=a,
                    noop=bool(cfg.get("noop")),
                    tp=tuple(cfg.get("tp") or (1, 0)))
              for li, ids, a in zip(cfg["lidx"], cfg["sets"], al)]
    held = sum(L.nl for L in layers)
    t_load = time.time() - t0
    if diag in ("noreg", "regonly") or only is not None:
        _send(sock, {"ready": True, "kind": f"DIAG {diag}", "held": held,
                     "graphs": 0, "pid": os.getpid(), "load_s": 0})
        print(f"helper daemon dev {dev_i}: DIAG {diag}, {held} experts, idle",
              flush=True)
        try:
            while sock.recv(1):
                pass
        except OSError:
            pass
        os._exit(0)
    run = Runner(H, I, E, kc, tcap, cfg.get("lim"), dev,
                 skip=bool(cfg.get("tm")), ydt=y.dtype)
    stream = torch.cuda.Stream(device=dev)
    gd = host.dev_ptr(glob.data_ptr())
    hd = host.dev_ptr(hdr.data_ptr())
    graphs = capture(
        run, layers,
        lambda i, T: (blk["x"][i, :T], blk["ids"][i, :T * kc],
                      blk["w"][i, :T * kc], blk["g_msk"][i, :T * kc]),
        lambda i, T: y[i, :T],
        lambda i: (gd, hd + (i * HDR + 1) * 4) if ack_mode == 1 else None,
        stream, (lambda i: tuple(base[k] + i * stride[k] for k in range(5)))
        if zc else None)
    nb = len(run.buckets)
    bucket_of = [0] * (tcap + 1)
    j = 0
    for T in range(1, tcap + 1):
        while run.buckets[j] < T:
            j += 1
        bucket_of[T] = j
    lib = _launcher()
    ex = (ctypes.c_uint64 * len(graphs))(*[gr.raw_cuda_graph_exec()
                                           for gr in graphs])
    bk = (ctypes.c_int * len(bucket_of))(*bucket_of)
    eng = lib.hl_create(1 if host.hip else 0, ack_mode,
                        dev_i if host.hip else _cu_ctx(), stream.cuda_stream,
                        glob.data_ptr(), hdr.data_ptr(), hd, ex, len(layers),
                        nb, bk, tcap, int(cfg.get("cpu", -1)))
    if not eng:
        _send(sock, {"error": "hl_create failed (vendor library or symbol "
                              "missing)"})
        return
    name = torch.cuda.get_device_name(dev)
    kind = (f"{name} {'hip ' + str(torch.version.hip) if host.hip else 'cuda'}"
            f" Triton FP4, ack {'graph' if ack_mode else 'stream'}"
            f"{', zero-copy' if zc else ''}")
    _send(sock, {"ready": True, "kind": kind, "held": held,
                 "graphs": len(graphs), "pid": os.getpid(),
                 "load_s": round(t_load, 1)})
    print(f"helper daemon {name} (dev {dev_i}) ready: {held} experts loaded "
          f"in {t_load:.0f} s, {len(graphs)} graphs", flush=True)

    def bye(why):
        s = (ctypes.c_uint64 * 8)()
        lib.hl_stats(eng, s)
        print(f"helper daemon dev {dev_i}: {s[0]} layer jobs, launch+ack "
              f"{s[1] / max(s[0], 1) / 1e3:.1f} us avg, {s[2] / 1e3:.0f} us "
              f"max, {s[3]} errors (last {s[4]}); {why}, exiting", flush=True)
        os._exit(0)     # no HIP teardown under the still-registered mapping

    import signal
    signal.signal(signal.SIGTERM, lambda *_: bye("SIGTERM"))
    signal.signal(signal.SIGINT, lambda *_: bye("SIGINT"))
    # M3p (dynamic helper cache, VLLM_MOE_W2_HELPER_DYN): the engine asks
    # for row changes; drops first (route -> no row), then loads (checkpoint
    # -> row, then map). The engine only drops experts no running step can
    # route here and maps an expert to the helper only after the reply.
    fs = torch.cuda.Stream(device=dev)
    nload = nbytes = 0
    tload = 0.0
    pf = None
    if "pf_x" in blk:       # HELPER_PF: warm the BLAS kernels up now
        pf = Prefill(H, I, E, cfg.get("lim"), dev)
        pf_x = host.dev_ptr(blk["pf_x"].data_ptr())
        pf_s = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(pf_s):
            for n in (8, 32, 128, 512):
                a = torch.zeros((n, H), dtype=pf.dt, device=dev) @ pf.w13
                a[:, :I] @ pf.w2
        pf_s.synchronize()
        fr, tt = torch.cuda.mem_get_info(dev)
        print(f"prompts on: {fr / 1e9:.2f} of {tt / 1e9:.1f} GB free",
              flush=True)

    def prompt(i, T, k):
        with torch.cuda.stream(pf_s):
            n = T * k

            def out(a, b, tok, yv):
                blk["pf_tok"][g, a:b].copy_(tok.to(torch.int32))
                for c in range(a, b, pf.N):     # fp16 via the work area
                    e = min(c + pf.N, b)
                    h = pf.cb[:e - c].to(torch.float16) if not pf.f16 \
                        else pf.cb[:e - c]
                    h.copy_(yv[c - a:e - a])
                    blk["pf_y"][g, c:e].copy_(h)
            m = pf.forward(layers[i], pf_x, blk["pf_ids"][:n].to(dev),
                           blk["pf_w"][:n].to(dev), blk["pf_own"].to(dev), k,
                           out)
            pf_s.synchronize()
        return m

    npf, tpf = 0, 0.0
    try:
        while True:
            m = _recv(sock)
            if "pf" in m:
                t1 = time.time()
                _send(sock, {"m": prompt(*m["pf"])})
                npf, tpf = npf + 1, tpf + time.time() - t1
                if npf % 400 == 0:
                    print(f"prompt jobs: {npf}, {tpf / npf * 1e3:.1f} ms avg",
                          flush=True)
                continue
            if "read" in m:
                # one expert back to the engine, checkpoint layout
                # [w1|w3, their scales, w2, its scales] -> shared block rb
                i, e = m["read"]
                L = layers[i]
                r = int(L.hmap_h[e])
                if r >= L.nl:
                    _send(sock, {"ok": 0, "why": "not held"})
                    continue
                a = 0
                with torch.cuda.stream(fs):
                    for src in (L.w13[r], L.s13[r], L.w2[r], L.s2[r]):
                        n = src.numel()
                        blk["rb"][g, a:a + n].copy_(src.reshape(-1),
                                                    non_blocking=True)
                        a += n
                fs.synchronize()
                _send(sock, {"ok": 1, "bytes": a})
                continue
            if "put" in m:
                # expert ea (shared block wb, same layout) takes eb's row.
                # The engine sends eb nowhere near this card any more, and
                # ea only after the reply. ea = -1: the copy only
                i, eb, ea = m["put"]
                L = layers[i]
                r = int(L.hmap_h[eb])
                if r >= L.nl:
                    _send(sock, {"ok": 0, "why": "not held"})
                    continue
                a = 0
                with torch.cuda.stream(fs):
                    if ea >= 0:
                        L.hmap[eb:eb + 1].fill_(L.nl)
                        L.hmap_h[eb] = L.nl
                        fs.synchronize()
                    for dst in (L.w13[r], L.s13[r], L.w2[r], L.s2[r]):
                        n = dst.numel()
                        dst.view(-1).copy_(blk["wb"][g, a:a + n],
                                           non_blocking=True)
                        a += n
                    fs.synchronize()
                    if ea >= 0:
                        L.hmap[ea:ea + 1].fill_(r)
                        L.hmap_h[ea] = r
                        fs.synchronize()
                _send(sock, {"ok": 1})
                continue
            if "stats" in m:
                # M3t: jobs and GPU busy time (launch -> ack) so far
                st = (ctypes.c_uint64 * 8)()
                lib.hl_stats(eng, st)
                _send(sock, {"jobs": st[0], "busy_ns": st[5],
                             "slow": st[6]})
                continue
            t1 = time.time()
            with torch.cuda.stream(fs):
                for i, e in m.get("drop", ()):
                    L = layers[i]
                    L.hmap[e:e + 1].fill_(L.nl)
                fs.synchronize()
                for i, r, e in m.get("load", ()):
                    L = layers[i]
                    nbytes += L.fill(r, e)
                    fs.synchronize()
                    L.hmap[e:e + 1].fill_(r)
                    nload += 1
                fs.synchronize()
            tload += time.time() - t1
            _send(sock, {"ok": 1, "loads": nload, "bytes": nbytes,
                         "load_s": round(tload, 3)})
    except (EOFError, OSError):
        pass
    print(f"helper daemon dev {dev_i}: {nload} dynamic loads, "
          f"{nbytes / 2**30:.1f} GiB in {tload:.1f} s", flush=True)
    bye("engine closed the socket")


def _cu_ctx() -> int:
    cu = ctypes.CDLL("libcuda.so.1")
    c = ctypes.c_void_p()
    cu.cuCtxGetCurrent(ctypes.byref(c))
    return c.value


# ---------------------------------------------------------------- selftest
_E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6,
                      -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def _dequant(w, s):
    t = _E2M1.to(w.device)
    v = torch.stack([t[(w & 15).long()], t[(w >> 4).long()]], -1).flatten(-2)
    return v * torch.exp2(s.float() - 127).repeat_interleave(32, dim=-1)


def _reference(L: Layer, x, ids, w, msk, kc, I, lim):
    """fp32 torch: y[t] = sum of this device's routes w * expert(x[t])."""
    T = x.shape[0]
    y = torch.zeros(T, x.shape[1], dtype=torch.float32, device=x.device)
    loc = L.hmap[ids.long().clamp(0, L.hmap.numel() - 1)].view(T, kc)
    on = (msk.view(T, kc) != 0) & (loc < L.nl)
    for t in range(T):
        for k in range(kc):
            if not on[t, k]:
                continue
            r = int(loc[t, k])
            h = _dequant(L.w13[r], L.s13[r]) @ x[t].float()
            g, u = h[:I], h[I:]
            if lim is not None:
                g, u = g.clamp(max=lim), u.clamp(-lim, lim)
            a = (g * torch.sigmoid(g) * u).half().float()
            y[t] += float(w.view(T, kc)[t, k]) * (_dequant(L.w2[r], L.s2[r])
                                                  @ a)
    return y


def selftest(a) -> None:
    dev = torch.device("cuda", a.dev)
    torch.cuda.set_device(dev)
    H, I, E, kc, topk = 5120, 2304, 384, 8, 6
    ck = Ckpt(a.ckpt)
    held = list(range(a.experts))
    t0 = time.time()
    L = Layer(ck, a.layer, held, H, I, E, dev)
    print(f"{torch.cuda.get_device_name(dev)}: layer {a.layer}, "
          f"{L.nl} experts loaded in {time.time() - t0:.1f} s", flush=True)
    run = Runner(H, I, E, kc, max(32, *map(int, a.tokens.split(","))),
                 a.lim, dev)
    gen = torch.Generator().manual_seed(0)
    st = torch.cuda.Stream(device=dev)
    pin = dict(pin_memory=True)
    for T in [int(t) for t in a.tokens.split(",")]:
        # routing: each token picks topk distinct experts out of 2x the held
        # set (about half hit this device), mask on for the first topk
        ids = torch.full((T, kc), E, dtype=torch.int32)
        msk = torch.zeros((T, kc), dtype=torch.int32)
        for t in range(T):
            pick = torch.randperm(min(E, 2 * a.experts), generator=gen)[:topk]
            ids[t, :topk] = pick.int()
            msk[t, :topk] = 1
        w = torch.rand((T, kc), generator=gen) * msk
        x = torch.randn((T, H), generator=gen).bfloat16() * a.xscale
        src = (x.pin_memory(), ids.view(-1).pin_memory(),
               w.view(-1).pin_memory(), msk.view(-1).pin_memory())
        yh = torch.zeros((T, H), dtype=torch.float32, **pin)
        zc = None
        if a.zc:
            hst = Host()
            zc = tuple(hst.dev_ptr(t.data_ptr()) for t in (*src, yh))
        with torch.cuda.stream(st):
            run.forward(L, T, src, yh, zc=zc)
        torch.cuda.synchronize(dev)
        ref = _reference(L, x.to(dev), ids.view(-1).to(dev),
                         w.view(-1).to(dev), msk.view(-1).to(dev), kc, I,
                         a.lim)
        err = float((yh.to(dev) - ref).abs().max() / ref.abs().max().clamp(
            min=1e-30))
        hit = int(((L.hmap[ids.view(-1).long().to(dev)] < L.nl)
                   & (msk.view(-1).to(dev) != 0)).sum())
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=st):
            run.forward(L, T, src, yh, zc=zc)
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(a.reps):
            g.replay()
        torch.cuda.synchronize(dev)
        us = (time.perf_counter() - t0) / a.reps * 1e6
        # kernels alone (no copies)
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2, stream=st):
            run.forward(L, T)
        for _ in range(5):
            g2.replay()
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(a.reps):
            g2.replay()
        torch.cuda.synchronize(dev)
        us2 = (time.perf_counter() - t0) / a.reps * 1e6
        nexp = int((run.sexp >= 0).sum())
        mb = nexp * (L.w13[0].numel() + L.s13[0].numel() + L.w2[0].numel()
                     + L.s2[0].numel()) / 1e6
        print(f"T={T:2d}: {hit:3d} routes on {nexp:2d} experts ({mb:6.1f} MB),"
              f" graph {us:7.1f} us (kernels only {us2:7.1f} us = "
              f"{mb / us2 * 1e3:4.0f} GB/s), rel err {err:.1e}"
              + ("  WRONG" if err > 2e-3 else ""), flush=True)


def breakdown(a) -> None:
    """M3u: where a helper job's time goes. Jobs like serving's: T tokens
    in the header, only `hit` routes on this device's experts. Per T:
    eager stage times (events) with zero-copy inputs and with device
    inputs; graph replay + sync (zero-copy, device inputs); an empty graph
    (ack kernel only) for the launch + completion floor."""
    dev = torch.device("cuda", a.dev)
    torch.cuda.set_device(dev)
    H, I, E, kc, topk = 5120, 2304, 384, 8, 6
    ck = Ckpt(a.ckpt)
    L = Layer(ck, a.layer, list(range(a.experts)), H, I, E, dev)
    run = Runner(H, I, E, kc, max(32, *map(int, a.tokens.split(","))),
                 a.lim, dev)
    hst = Host()
    st = torch.cuda.Stream(device=dev)
    gen = torch.Generator().manual_seed(0)
    name = torch.cuda.get_device_name(dev)
    print(f"{name}: layer {a.layer}, {L.nl} experts, hit {a.hit} routes "
          f"per job, reps {a.reps}", flush=True)

    def timed(fn, reps):
        for _ in range(3):
            fn()
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
            torch.cuda.synchronize(dev)
        return (time.perf_counter() - t0) / reps * 1e6

    for T in [int(t) for t in a.tokens.split(",")]:
        n = T * kc
        ids = torch.full((T, kc), E, dtype=torch.int32)
        msk = torch.zeros((T, kc), dtype=torch.int32)
        for t in range(T):
            # routes to experts this device does not hold (as in serving)
            ids[t, :topk] = (a.experts + torch.randperm(E - a.experts,
                             generator=gen)[:topk]).int()
            msk[t, :topk] = 1
        for h in range(min(a.hit, T * topk)):   # the hits, over all tokens
            ids[h % T, h // T] = (h // a.dup) % a.experts
        w = torch.rand((T, kc), generator=gen) * msk
        x = torch.randn((T, H), generator=gen).bfloat16()
        src = (x.pin_memory(), ids.view(-1).pin_memory(),
               w.view(-1).pin_memory(), msk.view(-1).pin_memory())
        yh = torch.zeros((T, H), dtype=torch.float32, pin_memory=True)
        zc = tuple(hst.dev_ptr(t.data_ptr()) for t in (*src, yh))
        # device inputs: the work buffers hold the same data
        run.xd[:T].copy_(src[0])
        run.ids[:n].copy_(src[1])
        run.w[:n].copy_(src[2])
        run.msk[:n].copy_(src[3])
        dz = (run.xd.data_ptr(), run.ids.data_ptr(), run.w.data_ptr(),
              run.msk.data_ptr(), run.yd.data_ptr())
        torch.cuda.synchronize(dev)
        out = []
        for tag, z in (("zero-copy", zc), ("device", dz)):
            gt = []
            for up in range(4):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=st):
                    run.forward(L, T, zc=z, upto=up)
                gt.append(timed(g.replay, a.reps))
            gus = gt[3]
            fr, w13, w2, cb = (gt[0], gt[1] - gt[0], gt[2] - gt[1],
                               gt[3] - gt[2])
            out.append(f"  {tag:9s}: front {fr:6.1f}  w13 {w13:6.1f}  w2 "
                       f"{w2:6.1f}  combine {cb:5.1f}  = {fr + w13 + w2 + cb:6.1f}"
                       f" us (graph prefixes); graph+sync {gus:6.1f} us")
        nexp = int((run.sexp >= 0).sum())
        # floor: a graph with one tiny kernel (launch + completion + sync)
        ack = torch.zeros(2, dtype=torch.int64, device=dev)
        g0 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g0, stream=st):
            ack.add_(1)
        fl = timed(g0.replay, a.reps)
        print(f"T={T:2d}: {nexp} experts computed, floor (1-kernel graph + "
              f"sync) {fl:5.1f} us", flush=True)
        for ln in out:
            print(ln, flush=True)


def main():
    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        _daemon(sys.argv[1])
        return
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ckpt", default="/models/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--tokens", default="1,2,4,8,16,32")
    ap.add_argument("--lim", type=float, default=10.0)
    ap.add_argument("--xscale", type=float, default=1.0)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--zc", type=int, default=1)
    ap.add_argument("--breakdown", action="store_true")
    ap.add_argument("--hit", type=int, default=2)
    ap.add_argument("--dup", type=int, default=1)
    a = ap.parse_args()
    if a.breakdown:
        breakdown(a)
        return
    selftest(a)


if __name__ == "__main__":
    main()
