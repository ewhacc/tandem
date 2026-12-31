# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""E2: missed experts computed on the CPU (DIRECT base cache, decode).

With VLLM_MOE_W2_CPU=1 a decode MoE layer no longer reads its non-resident
experts over PCIe. The descriptor build zeroes those pairs (the non-DIRECT
miss path), and the graph hands them to a CPU engine (moe_w2_cpu.cpp, built
with g++ at first use) through pinned memory:

  request  x (bf16), routing and a per-route CPU mask go to the layer's
           pinned block, then a doorbell word (seq * 128 + layer) is rung.
  CPU      a master thread + spinning workers compute the masked pairs from
           the same pinned 2-bit host rows the DIRECT path reads (AVX-512
           VNNI or AVX2, int8 activations per 32-group), write y (f32) and
           ack seq.
  join     after the layer's unpermute, one GPU thread polls the ack (with
           a timeout), then y is added to the layer output.

The GPU computes the resident experts while the CPU computes the misses.
Results are not bit-identical to the GPU path (CPU activation format and
summation order). Needs AVX-512 VNNI + VBMI, else AVX2 + FMA
(VLLM_MOE_W2_CPU_ISA=avx2 forces the AVX2 kernels). With VLLM_MOE_W2_VQ
the rows hold vector codes and the engine decodes them (AVX-512: one
8-weight table gather per group, ~0.55x the 2-bit kernel's rate at full
load on Genoa; AVX2: four 8-byte loads per row and k32, 0.87x on a 16c
Zen3, 0.48x on an 8c Zen2). Env:
VLLM_MOE_W2_CPU_THREADS (default: physical cores minus cores/16, at
least 1 and at most 4 held back: 8 cores -> 7, 64 -> 60).
"""

import ctypes
import hashlib
import os
import subprocess

import torch
import triton
import triton.language as tl

from vllm.logger import init_logger

logger = init_logger(__name__)

_ON = (os.getenv("VLLM_MOE_W2_CPU", "0") == "1"
       and os.getenv("VLLM_MOE_W2_BASE_DIRECT", "0") == "1")
# tokens per layer job (buffer stride): 64, or 128 when the decode graphs go above 64 (STEP_T: 64 streams with a
# drafter); at most TMAX in moe_w2_cpu.cpp, which gets it through w2e_set_tcap
_TCAP = 128 if 64 < int(os.getenv("VLLM_MOE_W2_PREFILL_T", "64")) <= 128 else 64
_KCAP = 8           # routes per token in the pinned blocks: max(8, model top-k), set at arm
_KMAX = 16          # = KMAX in moe_w2_cpu.cpp
_HDR = 16
_HINT_MAX = 128     # predicted ids per hint (LOOKA T cap 8 x top-K <= 16)
_SPIN = 20_000_000  # ack polls before the GPU gives up (error counted)
# CPU/PCIe split: per layer, up to this many missed experts (those routed by
# the most tokens first) are read over PCIe by the DIRECT path; the rest go
# to the CPU. 0 = every miss on the CPU.
_PCIE = int(os.getenv("VLLM_MOE_W2_CPU_PCIE", "0"))
# load-adaptive split: round(FRAC x missed routes) experts per layer go over
# PCIe (capped by _PCIE when set). The CPU's cost grows with routes, PCIe's
# with distinct experts, so batched steps shift work to the link. 0.10 was
# best at concurrency 1..8 on Genoa (0 experts at c1, ~2 per layer at c8).
_FRAC = float(os.getenv("VLLM_MOE_W2_CPU_PCIE_FRAC", "0.10"))
# full FP4 (VLLM_MOE_W2_FP4_FULL): every miss on the CPU, in FP4 from the FP4
# tier's host rows (the split machinery flags them, with no link share)
_FULL = os.getenv("VLLM_MOE_W2_FP4_FULL", "") != ""
_SPLIT = _PCIE > 0 or _FRAC > 0 or _FULL
# CPU cache prefetch (full FP4), VLLM_MOE_W2_CPU_PF (default 0 = off):
#   "slice": static row-slice split in the CPU engine (thread t owns the same
#            row blocks of every expert); bit-identical, epyc TP2 +2-3%.
#   "1":     slice + router-lookahead prefetch: layer L+1's predicted experts
#            minus the GPU-resident ones (VLLM_MOE_W2_CPU_PF_TOP ranks, fused
#            predictor kernels) are loaded into the pool's L2 between jobs.
#            The predictor runs on a graph side branch (PF_SIDE, default 1).
#            PF6 top4: GPU wait 51 -> 19 us/layer, 88.2 tok/s vs slice 84.0
#            (inline predictor PF4: 84.2), KL 0.0095 unchanged.
# Bench (epyc, 60 threads, 17.9 MiB experts): 2/3-expert jobs 160/216 ->
# 61/77 us when predicted right.
_PF_MODE = os.getenv("VLLM_MOE_W2_CPU_PF", "0") if _FULL else "0"
# VLLM_MOE_W2_CPU_SKIP_W=<frac> (default 0 = off): a CPU-bound route whose
# combine weight is below frac x its token's routed-weight sum is dropped
# (not computed anywhere: the expert stays flagged in cpu_row, so the GPU
# does not fetch it either). Only at >= VLLM_MOE_W2_CPU_SKIP_T tokens per
# step (default 4), so one stream stays exact. Cuts CPU expert jobs at
# batch 8-16 where the CPU path is the bottleneck.
_SKIP_W = float(os.getenv("VLLM_MOE_W2_CPU_SKIP_W", "0") or 0)
_SKIP_T = int(os.getenv("VLLM_MOE_W2_CPU_SKIP_T", "4"))
_PF = _PF_MODE in ("1", "slice")


@triton.jit
def _or(a, b):
    return a | b


@triton.jit
def _req_kernel(x_ptr, ids_ptr, w_ptr, slot_row_ptr, fslot_row_ptr, cpu_row_ptr,
                hx_addr, hids_addr, hw_addr, hmsk_addr, H, T, top_k, n_experts,
                n_pcie, fracq, rmap_ptr, hown_ptr, hmsk_h_addr, hhdr_h_addr,
                hcnt_ptr, wskip, n_ptr, hmin, hn_ptr, rst_ptr, hoff_ptr,
                htm_ptr, TM: tl.constexpr, HAS_F: tl.constexpr, SPLIT: tl.constexpr,
                ROWMAP: tl.constexpr, HELP: tl.constexpr, HALL: tl.constexpr,
                OFF: tl.constexpr, HOFF: tl.constexpr,
                CNT: tl.constexpr, WSKIP: tl.constexpr,
                KCAP: tl.constexpr, R: tl.constexpr, EP: tl.constexpr,
                BLOCK: tl.constexpr):
    """grid (T, cdiv(H, BLOCK)): copy x row t into the layer's pinned
    block; program (0, 0) also writes every route and the CPU mask (routes
    resident in neither GPU pool). SPLIT: the missed experts routed by the
    most tokens stay on the DIRECT path, min(n_pcie, round(fracq / 65536 x
    missed routes)) of them; the CPU's experts are flagged in cpu_row for
    the descriptor build. ROWMAP (planes files): only pinned experts
    (rmap_ptr[e] >= 0) can go over the link; cold ones stay on the CPU.
    HELP (helper warm set): missed routes to the helper's experts
    (hown_ptr[e] != 0) go to the helper's mask instead, before the split;
    HALL (alt split): every route to a helper expert, resident or not.
    CNT (dynamic helper): hcnt_ptr[e] += routes the main GPU does not
    serve (helper's and CPU's), the helper cache's hotness signal."""
    t = tl.program_id(0)
    hb = tl.program_id(1)
    h = hb * BLOCK + tl.arange(0, BLOCK)
    m = h < H
    hx = hx_addr.to(tl.pointer_type(tl.int16))
    tl.store(hx + t * H + h, tl.load(x_ptr + t * H + h, mask=m), mask=m)
    if (t == 0) & (hb == 0):
        r = tl.arange(0, R)
        rt = r // KCAP
        k = r % KCAP
        v = (rt < T) & (k < top_k)
        e = tl.load(ids_ptr + rt * top_k + k, mask=v, other=0)
        # capture warmups route garbage: only real expert ids go anywhere
        v = v & (e >= 0) & (e < n_experts)
        e = tl.where(v, e, 0)
        res = tl.load(slot_row_ptr + e, mask=v, other=0) >= 0
        if HAS_F:
            res = res | (tl.load(fslot_row_ptr + e, mask=v, other=0) >= 0)
        miss = v & (res == 0)
        # route stats (device, i64): valid, main-pool misses, misses to
        # helper experts, sent to the helper, CPU (end of program)
        tl.atomic_add(rst_ptr, tl.sum(v.to(tl.int64), axis=0))
        if HELP:
            own = v & (tl.load(hown_ptr + e, mask=v, other=0) != 0)
            if HALL:
                # alt split: the main GPU never serves the helper's experts
                # (remap drops them, resident or not), so all their routes
                # are the helper's or, below MIN_T, the CPU's (M3n, 12-20)
                miss = (miss & ~own) | own
                hm = own
            else:
                if HOFF:
                    # M4: the offload copies also take their misses
                    own = own | (v & (tl.load(hoff_ptr + e, mask=v, other=0)
                                      != 0))
                hm = miss & own
                if OFF:
                    # M4 load balancing (T >= OFF_T): every route to an
                    # offloaded expert is the helper's; the main GPU drops
                    # them (remap with the same row)
                    offm = v & (tl.load(hoff_ptr + e, mask=v, other=0) != 0)
                    tl.atomic_add(rst_ptr + 6, tl.sum((offm & ~miss).to(
                        tl.int64), axis=0))
                    miss = miss | offm
                    hm = hm | offm
            tl.atomic_add(rst_ptr + 1, tl.sum(miss.to(tl.int64), axis=0))
            tl.atomic_add(rst_ptr + 2, tl.sum(hm.to(tl.int64), axis=0))
            # VLLM_MOE_W2_HELPER_MIN_T: smaller calls leave them to the CPU
            # (it holds every expert; alt split needs HELPER_RAM_SKIP=0)
            hm = hm & (T >= hmin)
            miss = miss & ~hm
            hmh = hmsk_h_addr.to(tl.pointer_type(tl.int32))
            tl.store(hmh + r, hm.to(tl.int32))
            if TM:
                # per token: bit c = card c has routes of this token (the
                # ownership rows hold card + 1); the join reads only those
                # cards' y rows
                cv = tl.load(hown_ptr + e, mask=v, other=0)
                if HOFF:
                    cv += tl.load(hoff_ptr + e, mask=v, other=0)
                bit = tl.where(hm, tl.full((R,), 1, tl.int32) << (cv - 1), 0)
                tmv = tl.reduce(tl.reshape(bit, (R // KCAP, KCAP)), 1, _or)
                rt1 = tl.arange(0, R // KCAP)
                tl.store(htm_ptr + rt1, tmv, mask=rt1 < T)
            # helper route count -> its header word 3 (0: no job, no ring)
            hhd = hhdr_h_addr.to(tl.pointer_type(tl.int32))
            hn = tl.sum(hm.to(tl.int32), axis=0)
            tl.atomic_add(rst_ptr + 3, hn.to(tl.int64))
            # tokens of helper jobs: each device reads x and writes y for all
            # T rows of a rung layer (link bytes, M3p)
            tl.atomic_add(rst_ptr + 5, (hn > 0).to(tl.int64) * T)
            tl.store(hhd + 3, hn)
            # and to the device (hn_ptr): ring / wait / add read it there,
            # no pinned read-back per layer (M3g, 12-20)
            tl.store(hn_ptr, hn)
            if CNT:
                tl.atomic_add(hcnt_ptr + e, tl.full((R,), 1, tl.int32),
                              mask=miss | hm)
        else:
            tl.atomic_add(rst_ptr + 1, tl.sum(miss.to(tl.int64), axis=0))
        if SPLIT:
            if R > 32:
                # tokens per missed expert (histogram, bin EP-1 = no route); the
                # n_link link-capable experts with the most routes (ties: lower
                # id) stay DIRECT, found with one sort of the EP per-expert keys
                # cnt * EP + (EP - 1 - id) (unique; the old pairwise O(R^2)
                # ranking cost 81 us/layer at T=32, RQ1205)
                cnt = tl.histogram(tl.where(miss, e, EP - 1), EP)
                ex = tl.arange(0, EP)
                exv = ex < n_experts
                lok = exv & (cnt > 0)
                if ROWMAP:
                    lok = lok & (tl.load(rmap_ptr + ex, mask=exv, other=-1) >= 0)
                key = tl.where(lok, cnt * EP + (EP - 1 - ex), 0)
                n_miss = tl.sum(miss.to(tl.int32), axis=0)
                n_link = tl.minimum(n_pcie, (n_miss * fracq + 32768) >> 16)
                srt = tl.sort(key, descending=True)
                thr = tl.sum(tl.where(ex == n_link - 1, srt, 0), axis=0)
                direct = lok & (key >= thr) & (n_link > 0)
                tl.store(cpu_row_ptr + ex, ((cnt > 0) & exv & ~direct).to(tl.int32), mask=exv)
                tl.debug_barrier()
                cpu = miss & (tl.load(cpu_row_ptr + e, mask=v, other=0) != 0)
                if HELP:
                    # the main GPU skips the helper's routes like the CPU's
                    tl.debug_barrier()
                    tl.store(cpu_row_ptr + e, tl.full((R,), 1, tl.int32), mask=hm)
            else:
                # few routes (<= 4 tokens): the pairwise ranking is cheaper
                # than the sort (1.4 vs 4.3 us/layer, RQ1205)
                # tokens per missed expert; rank distinct experts by
                # (count desc, id asc); the first n_pcie stay DIRECT
                same = (e[:, None] == e[None, :]) & miss[:, None] & miss[None, :]
                cnt = tl.sum(same.to(tl.int32), axis=1)
                if ROWMAP:
                    link_ok = miss & (tl.load(rmap_ptr + e, mask=v, other=-1) >= 0)
                else:
                    link_ok = miss
                first = link_ok & (tl.sum((same & (r[None, :] < r[:, None])).to(tl.int32),
                                          axis=1) == 0)
                ahead = (first[None, :] & ((cnt[None, :] > cnt[:, None])
                         | ((cnt[None, :] == cnt[:, None]) & (e[None, :] < e[:, None]))))
                rank = tl.sum(ahead.to(tl.int32), axis=1)
                n_miss = tl.sum(miss.to(tl.int32), axis=0)
                n_link = tl.minimum(n_pcie, (n_miss * fracq + 32768) >> 16)
                cpu = miss & ~(link_ok & (rank < n_link))
                ex = tl.arange(0, EP)
                tl.store(cpu_row_ptr + ex, tl.zeros((EP,), tl.int32), mask=ex < n_experts)
                tl.debug_barrier()
                if HELP:
                    # the main GPU skips the helper's routes like the CPU's
                    tl.store(cpu_row_ptr + e, tl.full((R,), 1, tl.int32), mask=cpu | hm)
                else:
                    tl.store(cpu_row_ptr + e, tl.full((R,), 1, tl.int32), mask=cpu)
        else:
            cpu = miss
        hi = hids_addr.to(tl.pointer_type(tl.int32))
        hw = hw_addr.to(tl.pointer_type(tl.float32))
        hm = hmsk_addr.to(tl.pointer_type(tl.int32))
        tl.store(hi + r, e.to(tl.int32))
        wv = tl.load(w_ptr + rt * top_k + k, mask=v, other=0.0).to(tl.float32)
        tl.store(hw + r, wv)
        if WSKIP:
            # per-token weight sum over its KCAP route lanes; low routes
            # leave the CPU mask only (cpu_row above still flags their
            # expert, so the GPU skips them too: dropped)
            ws = tl.sum(tl.reshape(wv, (R // KCAP, KCAP)), axis=1)
            wsb = tl.reshape(tl.broadcast_to(ws[:, None], (R // KCAP, KCAP)), (R,))
            cpu = cpu & (wv >= wskip * wsb)
        tl.store(hm + r, cpu.to(tl.int32))
        # CPU route count (device): ring / wait / add skip a layer with none
        # (PQ1214: ~475 us/token of CPU-path kernels with nothing to send)
        tl.store(n_ptr, tl.sum(cpu.to(tl.int32), axis=0))
        tl.atomic_add(rst_ptr + 4, tl.sum(cpu.to(tl.int64), axis=0))


@triton.jit
def _ring_kernel(seq_ptr, bump, hdr_addr, glob_addr, key, T, n_ptr):
    """Single program: (first layer) advance seq, publish T, ring -- only
    when the layer has CPU routes (n_ptr, from _req_kernel). The engine acts
    on doorbell changes only, and the GPU waits for each ack before the next
    ring, so a layer without a ring is simply not a job."""
    s = tl.load(seq_ptr) + bump
    tl.store(seq_ptr, s)
    if tl.load(n_ptr) == 0:
        return
    hd = hdr_addr.to(tl.pointer_type(tl.int32))
    tl.store(hd + 2, T)
    s = tl.inline_asm_elementwise("fence.sc.sys;\n\tmov.b32 $0, $1;", "=r,r",
                                  [s], dtype=tl.int32, is_pure=False, pack=1)
    g = glob_addr.to(tl.pointer_type(tl.int64))
    tl.store(g, s.to(tl.int64) * 128 + key)


@triton.jit
def _gring_kernel(seq_ptr, hdr_addr, glob_addr, key, T, n_ptr, HSTRIDE,
                  G: tl.constexpr):
    """Helper doorbell (after _ring_kernel, same seq). n_ptr: the layer's
    helper route count, written to the device by _req_kernel. With none,
    nothing at all (no host access; the helper waits and adds skip on the
    same count; M3g 12-20: the old pinned read-back plus direct ack and
    unconditional waits cost ~13% at b1 with two helpers). Else every
    device gets T and the count, then its doorbell. G > 1 (helper group,
    RG1207): device g's header is HSTRIDE int32 words further and its
    doorbell 8 int64 words further."""
    n = tl.load(n_ptr)
    if n == 0:
        return
    s = tl.load(seq_ptr)
    hd = hdr_addr.to(tl.pointer_type(tl.int32))
    for d in tl.static_range(G):
        tl.store(hd + d * HSTRIDE + 2, T)
        if d > 0:
            tl.store(hd + d * HSTRIDE + 3, n)
    s = tl.inline_asm_elementwise("fence.sc.sys;\n\tmov.b32 $0, $1;", "=r,r",
                                  [s], dtype=tl.int32, is_pure=False, pack=1)
    g = glob_addr.to(tl.pointer_type(tl.int64))
    for d in tl.static_range(G):
        tl.store(g + d * 8, s.to(tl.int64) * 128 + key)


@triton.jit
def _add_if_kernel(out_ptr, hy_addr, n_ptr, H, BLOCK: tl.constexpr):
    """_add_kernel when the helper had routes (n_ptr: _gring_kernel's copy
    of header word 3). HF1207d: every program reading word 3 from the pinned
    header cost 45 us/layer at BLOCK 1024 (20 programs) and 332 at BLOCK 32
    (640), even with no helper job; the CPU's own zero-copy add is 3 us."""
    t = tl.program_id(0)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    n = tl.load(n_ptr)
    m = (h < H) & (n != 0)
    hy = hy_addr.to(tl.pointer_type(tl.float32))
    o = tl.load(out_ptr + t * H + h, mask=m).to(tl.float32)
    o += tl.load(hy + t * H + h, mask=m, volatile=True)
    tl.store(out_ptr + t * H + h, o.to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _add_multi_kernel(out_ptr, ya_ptr, n_ptr, H, tm_ptr, TM: tl.constexpr,
                      G: tl.constexpr, BLOCK: tl.constexpr,
                      F16: tl.constexpr):
    """_add_if_kernel for a helper group: out += sum over the G devices' y
    (ya_ptr: G addresses, host-pinned or P2P device memory), g in order.
    TM: tm_ptr[t] = the cards with routes of token t; other rows are zero
    and are not read. F16: the y rows are fp16."""
    t = tl.program_id(0)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    n = tl.load(n_ptr)
    m = (h < H) & (n != 0)
    o = tl.load(out_ptr + t * H + h, mask=m).to(tl.float32)
    tm = tl.load(tm_ptr + t) if TM else 0
    for d in tl.static_range(G):
        hy = tl.load(ya_ptr + d).to(
            tl.pointer_type(tl.float16 if F16 else tl.float32))
        md = m & (((tm >> d) & 1) != 0) if TM else m
        o += tl.load(hy + t * H + h, mask=md, other=0.0,
                     volatile=True).to(tl.float32)
    tl.store(out_ptr + t * H + h, o.to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _fetch_kernel(ya_ptr, yl_ptr, n_ptr, tm_ptr, T, H, g, G, tcap,
                  BLOCK: tl.constexpr, F16: tl.constexpr):
    """HELPER_EARLY, grid (T * K, cdiv(H, BLOCK)): copy the rows card g
    computed (tm_ptr bits; HELPER_SCALE: also the cards g + G * k it stands
    for) from host memory to the layer-shared device buffer yl [cards, tcap,
    H], unread rows are left as they are (the add skips them too)."""
    r = tl.program_id(0)
    t = r % T
    d = g + G * (r // T)
    if tl.load(n_ptr) == 0:
        return
    if ((tl.load(tm_ptr + t) >> d) & 1) == 0:
        return
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = h < H
    hy = tl.load(ya_ptr + d).to(
        tl.pointer_type(tl.float16 if F16 else tl.float32))
    v = tl.load(hy + t * H + h, mask=m, volatile=True)
    tl.store(yl_ptr + (d * tcap + t) * H + h, v, mask=m)


@triton.jit
def _hint_kernel(pred_ptr, n, hids_addr, hhdr_addr, hseq_ptr, res_ptr,
                 BLOCK: tl.constexpr, RES: tl.constexpr):
    """Single program: post a router-lookahead prediction (n expert ids) to
    the layer's hint block, then bump its seq. Hints only: a torn read on
    the host costs a wasted or missed readahead, never a wrong result.
    RES: res_ptr is the layer's FP4-pool slot row; GPU-resident experts are
    posted as -1 (only the expected CPU misses are prefetched)."""
    i = tl.arange(0, BLOCK)
    hi = hids_addr.to(tl.pointer_type(tl.int32))
    e = tl.load(pred_ptr + i, mask=i < n, other=-1)
    if RES:
        r = tl.load(res_ptr + tl.maximum(e, 0), mask=(i < n) & (e >= 0),
                    other=-1)
        e = tl.where(r >= 0, -1, e)
    tl.store(hi + i, e, mask=i < n)
    tl.debug_barrier()
    s = tl.load(hseq_ptr) + 1
    tl.store(hseq_ptr, s)
    hd = hhdr_addr.to(tl.pointer_type(tl.int32))
    tl.store(hd + 2, n)
    s = tl.inline_asm_elementwise("fence.sc.sys;\n\tmov.b32 $0, $1;", "=r,r",
                                  [s], dtype=tl.int32, is_pure=False, pack=1)
    tl.store(hd, s)


@triton.jit
def _lk_scores(x_ptr, w_ptr, b_ptr, out_ptr, T, H, E, sx, sw,
               SCORE: tl.constexpr, HAS_B: tl.constexpr, BT: tl.constexpr,
               BN: tl.constexpr, BK: tl.constexpr):
    """Router lookahead, part 1: scores [T, E] f32 of router w [E, H] for
    x [T, H] (SCORE 0 sigmoid, 1 sqrtsoftplus) + bias, BN experts a program."""
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    t = tl.arange(0, BT)
    acc = tl.zeros((BT, BN), dtype=tl.float32)
    for k0 in range(0, H, BK):
        k = k0 + tl.arange(0, BK)
        xv = tl.load(x_ptr + t[:, None] * sx + k[None, :],
                     mask=(t[:, None] < T) & (k[None, :] < H),
                     other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + n[:, None] * sw + k[None, :],
                     mask=(n[:, None] < E) & (k[None, :] < H),
                     other=0.0).to(tl.float32)
        acc += tl.sum(xv[:, None, :] * wv[None, :, :], axis=2)
    if SCORE == 1:
        sp = tl.maximum(acc, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(acc)))
        sc = tl.sqrt(sp)
    else:
        sc = 1.0 / (1.0 + tl.exp(-acc))
    if HAS_B:
        sc += tl.load(b_ptr + n, mask=n < E, other=0.0)[None, :]
    tl.store(out_ptr + t[:, None] * E + n[None, :], sc,
             mask=(t[:, None] < T) & (n[None, :] < E))


@triton.jit
def _lk_post(sc_ptr, T, E, res_ptr, hids_addr, hhdr_addr, hseq_ptr,
             K: tl.constexpr, BE: tl.constexpr, RES: tl.constexpr,
             own_ptr=None, HELD: tl.constexpr = False):
    """Part 2 (one program): top-K of each row (ties -> lowest index, like
    the torch path closely enough for a hint), GPU-resident experts posted
    as -1 (HELD: also those a helper card computes, own_ptr[e] != 0: the CPU
    read them from RAM for nothing, 250-300 GB/s at 8 streams, M10), ids [T, K] to the hint block, then the seq bump (as _hint_kernel)."""
    hi = hids_addr.to(tl.pointer_type(tl.int32))
    e = tl.arange(0, BE)
    for t in range(0, T):
        v = tl.load(sc_ptr + t * E + e, mask=e < E, other=float("-inf"))
        for j in tl.static_range(K):
            m = tl.max(v, axis=0)
            idx = tl.min(tl.where(v == m, e, BE), axis=0)
            out = idx
            if RES:
                r = tl.load(res_ptr + idx)
                out = tl.where(r >= 0, -1, idx)
            if HELD:
                out = tl.where(tl.load(own_ptr + idx) != 0, -1, out)
            tl.store(hi + t * K + j, out)
            v = tl.where(e == idx, float("-inf"), v)
    tl.debug_barrier()
    s = tl.load(hseq_ptr) + 1
    tl.store(hseq_ptr, s)
    hd = hhdr_addr.to(tl.pointer_type(tl.int32))
    tl.store(hd + 2, T * K)
    s = tl.inline_asm_elementwise("fence.sc.sys;\n\tmov.b32 $0, $1;", "=r,r",
                                  [s], dtype=tl.int32, is_pure=False, pack=1)
    tl.store(hd, s)


_LK_FUSED = os.getenv("VLLM_MOE_W2_CPU_PF_FUSED", "1") == "1"
# the predictor runs on a side stream (a parallel branch of the decode graph),
# forked when layer L posts its hint and joined before layer L's MoE forward
# returns (hint_join), so it overlaps the layer's expert work instead of
# adding ~0.5 ms/step to the critical path (PF4 dry)
_LK_SIDE = os.getenv("VLLM_MOE_W2_CPU_PF_SIDE", "1") == "1"
# leave the helper cards' experts out of the CPU cache prefetch
_LK_HELD = os.getenv("VLLM_MOE_W2_CPU_PF_HELD_SKIP", "1") == "1"
_lk_buf = None
_lk_side = None
_lk_pend = False


def hint_predict(layer_key: int, x: torch.Tensor, w: torch.Tensor, b,
                 scoring: str, k: int) -> bool:
    """In-graph (decode), cache-prefetch mode: router lookahead for layer_key
    fused into two kernels (scores; top-k + residency filter + post) instead
    of the ~9 small torch kernels of moe_w2_looka._predict (PF3: those cost
    ~8% of decode at 84 tok/s). False -> the caller uses the torch path."""
    global _lk_buf
    i = _S.key_idx.get(layer_key)
    if (not _LK_FUSED or not _PF or not on() or _S.hhdr is None or i is None
            or scoring not in ("sigmoid", "sqrtsoftplus") or k != 8):
        return False
    T, H = x.shape
    E = w.shape[0]
    if T > 8 or T * k > _HINT_MAX or x.stride(1) != 1 or w.stride(1) != 1:
        return False
    if _lk_buf is None or _lk_buf.shape[1] != E or _lk_buf.device != x.device:
        _lk_buf = torch.empty((8, E), dtype=torch.float32, device=x.device)
    from vllm.model_executor.layers.quantization.utils import moe_w2_delta
    t = moe_w2_delta._TIER
    res = t.slot_table[layer_key] if t is not None else None
    global _lk_side, _lk_pend
    if _LK_SIDE:
        if _lk_side is None:
            _lk_side = torch.cuda.Stream(device=x.device)
        _lk_side.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(_lk_side):
            _lk_launch(x, w, b, T, H, E, res, i, scoring, k)
        _lk_pend = True
    else:
        _lk_launch(x, w, b, T, H, E, res, i, scoring, k)
    return True


def hint_join() -> None:
    """End of a MoE layer's decode forward: join the side-stream predictor
    forked in this layer (no-op otherwise)."""
    global _lk_pend
    if _lk_pend:
        torch.cuda.current_stream().wait_stream(_lk_side)
        _lk_pend = False


def _lk_launch(x, w, b, T, H, E, res, i, scoring, k) -> None:
    # one expert per program, a [T, 512] x tile (T-sized: an 8-row tile with
    # 8 experts a program ran 71 us; this 5.6 us + 2.4 us post vs ~23 us torch)
    _lk_scores[(E,)](
        x, w, b if b is not None else _lk_buf, _lk_buf, T, H, E,
        x.stride(0), w.stride(0), SCORE=1 if scoring == "sqrtsoftplus" else 0,
        HAS_B=b is not None, BT=triton.next_power_of_2(T), BN=1, BK=512,
        num_warps=1)
    # below HELPER_MIN_T the CPU computes the helpers' experts itself
    held = (_LK_HELD and bool(_S.g_eng) and T >= _S.hmin
            and _S.g_snap is not None)
    _lk_post[(1,)](_lk_buf, T, E, res if res is not None else _S.hseq,
                   _S.hids[i].data_ptr(), _S.hhdr[i].data_ptr(), _S.hseq,
                   K=k, BE=triton.next_power_of_2(E), RES=res is not None,
                   own_ptr=_S.g_snap[i] if held else _S.hseq, HELD=held,
                   num_warps=1)


@triton.jit
def _gtime(dep):
    return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r",
                                     [dep], dtype=tl.int64, is_pure=False,
                                     pack=1)


@triton.jit
def _wait_kernel(seq_ptr, hdr_addr, err_ptr, wait_ptr, n_ptr,
                 SPIN: tl.constexpr, CHK: tl.constexpr):
    """Poll the ack; wait_ptr[0] += ns spent here, wait_ptr[1] += 1. CHK:
    no wait when n_ptr (the layer's route count) is 0 (nothing was rung)."""
    if CHK:
        if tl.load(n_ptr) == 0:
            return
    s = tl.load(seq_ptr)
    t0 = _gtime(s)
    ack = hdr_addr.to(tl.pointer_type(tl.int32)) + 1
    a = tl.load(ack, volatile=True)
    i = 0
    while (a != s) & (i < SPIN):
        a = tl.load(ack, volatile=True)
        i += 1
    if a != s:
        tl.atomic_add(err_ptr, 1)
    tl.atomic_add(wait_ptr, _gtime(a) - t0)
    tl.atomic_add(wait_ptr + 1, 1)


_ZC_BLOCK = int(os.getenv("VLLM_MOE_W2_CPU_ADD_BLOCK", "32"))
# The helper GPU's result add keeps the old 1024 block: with 32 the helper
# path was slower (RG8, rome 4090 main + 6000 Ada helper: 29.1 vs 31.0 tok/s,
# helper wait 28 vs 23 us/layer). RG10 (2 reps): CPU 32 + helper 1024
# 30.1/30.9, both 1024 30.1/30.1, both 32 28.2/28.8; one A6000 CPU add
# 32 26.0 vs 1024 25.3.
# HF1207e (epyc, full FP4, helper GPU 1): those runs read the route count
# from the pinned header in every add program (the cost grew with the
# program count). With _gring_kernel's device copy, 32 wins: b1 131.5 vs
# 118.1 (1024), b8 273.7 vs 246.1; CPU only 130.1 / 205.8.
_HELPER_ADD_BLOCK = int(os.getenv("VLLM_MOE_W2_HELPER_ADD_BLOCK", "32"))

# The helpers' results come over PCIe on a side stream (a parallel branch of
# the decode graph) while the main GPU runs its own experts: per card wait for
# the ack, then copy its rows to device memory; the join only adds. Same
# values in the same order as reading host memory in the add. Needs the token
# bitmask. The helper wait KPI then counts side-stream time.
_EARLY = os.getenv("VLLM_MOE_W2_HELPER_EARLY", "0") == "1"
# ROCm daemons: the cards return their sums as fp16 (half the PCIe bytes; the
# main GPU adds them to a bf16 row). 0: fp32
_Y16 = os.getenv("VLLM_MOE_W2_HELPER_Y16", "1") == "1"
_FETCH_BLOCK = int(os.getenv("VLLM_MOE_W2_HELPER_FETCH_BLOCK", "32"))


@triton.jit
def _add_kernel(out_ptr, hy_addr, H, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = h < H
    hy = hy_addr.to(tl.pointer_type(tl.float32))
    o = tl.load(out_ptr + t * H + h, mask=m).to(tl.float32)
    o += tl.load(hy + t * H + h, mask=m, volatile=True)
    tl.store(out_ptr + t * H + h, o.to(out_ptr.dtype.element_ty), mask=m)


class _S:
    armed = False
    lib = None
    eng = None
    key_idx: dict = {}        # layer_key -> block index
    first_key = None
    H = 0
    hdr = glob = ids = w = msk = x = y = None
    seq = None                # [1] i32 device: forwards seen
    n_cpu = None              # [n_keys] i32 device: CPU routes this call
    rstat = None              # [8] i64 device: route stats (_req_kernel)
    cpu_rows = None           # [n_keys, E] i32 device: CPU experts (split)
    rmap = None               # [n_keys, E] i32 device: pinned row per expert
                              # (-1 = cold, planes files) when RAM_GB is set
    cold = None               # {key: (rowmap, fds)}: planes-file cold rows
    hhdr = hids = hseq = None  # cold-read hints (moe_w2_looka COLD_HINT)
    E = 0
    err = None                # [1] i32 device: ack timeouts
    # helper warm set next to the CPU engine (moe_w2_helper warm_sets)
    g_eng = None
    g_hdr = g_glob = g_msk = g_y = None
    g_own = None              # [n_keys, E] i32 pinned host: helper-held experts
    g_snap = None             # [n_keys, E] i32 device: per-call copy of g_own
    g_fb = None               # [n_keys] i32 device: fallback main expert
    g_cnt = None              # [n_keys, E] i32 device: non-main routes (dyn)
    g_dyn = None              # _DynHelper
    g_pdyn = None             # _ProcDyn (M3p)
    g_offd = None             # [n_keys, E] i32 device: offload copies (M4)
    g_offmap = None           # [n_keys, E] i32 device: e, or -1 if offloaded
    t_serve = 0.0             # monotonic time serving began
    serving = False           # vLLM's graph capture is over
    g_wait = None
    g_n = None                # [n] i32 device: helper route count per layer
    g_yd = None               # [G, n, tcap, H] f32 device: helper y over P2P
    g_tm = None               # [n, tcap] i32 device: cards per token (bits)
    g_G = 1                   # helper devices (a group: RG1207)
    g_ya = None               # [n, G] i64 device: per layer each device's y
    g_yl = None               # [G, tcap, H] f32 device: fetched rows (EARLY)
    g_yla = None              # [G] i64 device: its addresses
    g_side = None             # the fetch's stream
    helpers = g_engs = None
    hp_y = None               # helper prefill: y per helper device
    pf = None                 # helper prompts (_PromptHelpers)
    g_split = False           # alt split: the helper owns half the hot set
    hmin = 1                  # effective VLLM_MOE_W2_HELPER_MIN_T
    helper = None


def on() -> bool:
    return _ON and _S.armed


def _core_cpus() -> list[int]:
    """One logical CPU (the first SMT sibling) per physical core this
    process may run on, in core order."""
    allowed = sorted(os.sched_getaffinity(0))
    out, seen = [], set()
    for c in allowed:
        try:
            sib = open(f"/sys/devices/system/cpu/cpu{c}/topology/"
                       "thread_siblings_list").read().strip()
        except OSError:
            sib = str(c)
        if sib not in seen:
            seen.add(sib)
            out.append(c)
    return out


def _pool_cpus() -> list[int] | None:
    """VLLM_MOE_W2_CPU_CORES="2-15" (or "2,3,9-15"): explicit logical CPUs
    for the CPU-expert pools of all ranks (each rank takes its own block,
    rank 0 the top), pinned even outside this process's affinity mask, so
    vLLM's own threads can be confined elsewhere with taskset. None = off."""
    spec = os.getenv("VLLM_MOE_W2_CPU_CORES", "").strip()
    if not spec:
        return None
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def _physical_cores() -> int:
    pc = _pool_cpus()
    if pc is not None:
        # the explicit pool list leaves vLLM its own cores: no reserve
        return max(1, len(pc) + max(1, min(4, len(pc) // 16)))
    return max(1, len(_core_cpus()))


def _build():
    flags = open("/proc/cpuinfo").read().split()
    isa = os.getenv("VLLM_MOE_W2_CPU_ISA", "")
    if not isa:
        isa = ("avx512" if all(f in flags for f in
                               ("avx512_vnni", "avx512vbmi", "avx512bw"))
               else "avx2")
    if isa == "avx2" and not all(f in flags for f in ("avx2", "fma")):
        raise RuntimeError("CPU lacks AVX2 + FMA")
    cflags = ["-march=native"] + (["-mno-avx512f"] if isa == "avx2" else [])
    src = os.path.join(os.path.dirname(__file__), "moe_w2_cpu.cpp")
    code = open(src, "rb").read() + " ".join(cflags).encode()
    tag = hashlib.sha256(code).hexdigest()[:12]
    d = os.path.join(os.path.expanduser("~/.cache/vllm"), "moe_w2_cpu")
    os.makedirs(d, exist_ok=True)
    so = os.path.join(d, f"moe_w2_cpu-{tag}.so")
    if not os.path.exists(so):
        tmp = f"{so}.{os.getpid()}.tmp"
        subprocess.run(["g++", "-O3", *cflags, "-std=c++17", "-shared",
                        "-fPIC", "-o", tmp, src, "-lpthread", "-ldl"], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    lib.w2e_set_tcap.restype = ctypes.c_int
    lib.w2e_set_tcap.argtypes = [ctypes.c_int]
    if lib.w2e_set_tcap(_TCAP) != _TCAP:
        raise RuntimeError(f"moe_w2 CPU engine: token cap {_TCAP} refused")
    lib.w2e_create.restype = ctypes.c_void_p
    lib.w2e_create.argtypes = (
        [ctypes.c_int, ctypes.c_void_p] + [ctypes.c_uint64] * 4
        + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_int]
        + [ctypes.c_void_p] * 8)
    lib.w2e_create_gpu.restype = ctypes.c_void_p
    lib.w2e_create_gpu.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_void_p])
    lib.w2e_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.w2e_destroy.argtypes = [ctypes.c_void_p]
    lib.w2e_isa.restype = ctypes.c_char_p
    lib.w2e_cold.restype = ctypes.c_int
    lib.w2e_cold.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                             ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.w2e_hint.restype = ctypes.c_int
    lib.w2e_hint.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2
    lib.w2e_fp4.restype = ctypes.c_int
    lib.w2e_fp4.argtypes = [ctypes.c_void_p]
    lib.w2e_row_div.restype = ctypes.c_int
    lib.w2e_row_div.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.w2e_pf.restype = ctypes.c_int
    lib.w2e_pf.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                           ctypes.c_void_p, ctypes.c_int]
    lib.w2e_pf_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.w2e_vq.restype = ctypes.c_int
    lib.w2e_vq.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                           ctypes.c_float]
    return lib


def _vq_table():
    """VLLM_MOE_W2_VQ table (raw e4m3 [P, 8]) -> (u8 [P, 8] int8(w / cs) ^
    0x80, cs): cs the power of two that puts max |w| in 64..127 (1/16 for
    the e2m1-range tables; 96% of the e4m3 entries stay exact)."""
    import math

    import numpy as np
    raw = np.fromfile(os.environ["VLLM_MOE_W2_VQ"], dtype=np.uint8)
    C = torch.from_numpy(raw.copy()).view(torch.float8_e4m3fn).float().view(-1, 8)
    m = float(C.abs().max())
    cs = 2.0 ** -math.floor(math.log2(127 / m)) if m > 0 else 1.0
    q = (C / cs).round().clamp(-127, 127).to(torch.int8).view(torch.uint8) ^ 0x80
    return q.contiguous().numpy(), cs


def _all_resident(btier, keys, E: int) -> bool:
    """FR1204b: when the GPU pool has a slot for every expert this rank owns,
    no decode route needs the CPU once the pool has filled (it starts nearly
    cold and fills on demand), but the request kernel would still copy every
    hidden row to pinned RAM on every layer (8-15% of a 2x PRO 6000
    batch-16/32 step). Leave the path unarmed then (VLLM_MOE_W2_CPU_FORCE=1
    keeps it); misses before the pool fills go to the DIRECT path, as with
    VLLM_MOE_W2_CPU=0 (FR1204b)."""
    if os.getenv("VLLM_MOE_W2_CPU_FORCE", "0") == "1":
        return False
    from vllm.model_executor.layers.quantization.utils import moe_w2_ep
    own = sum(1 for e in range(E) if moe_w2_ep.local(e)) * len(keys)
    slots = int(getattr(btier, "n_slots", 0))
    if slots < own:
        return False
    logger.info("moe_w2 CPU experts: not armed - the GPU pool has %d slots for "
                "the %d own experts of %d layers (VLLM_MOE_W2_CPU_FORCE=1 to "
                "arm)", slots, own, len(keys))
    return True


def arm(btier) -> None:
    """After the layers are built, before graph capture."""
    if not _ON or _S.armed or btier is None:
        return
    # every route of a token must reach the CPU mask: the request kernel
    # walks KCAP routes per token, so a model with more (Qwen3.8: top-10)
    # would silently drop its missed routes past the 8th
    global _KCAP
    try:
        from vllm.config import get_current_vllm_config
        _tk = int(getattr(get_current_vllm_config().model_config.hf_text_config,
                          "num_experts_per_tok", 8) or 8)
    except Exception:  # noqa: BLE001 - no config here: request() still refuses
        _tk = 8        # a wider top-k loudly instead of dropping routes
    if _tk > _KMAX:
        raise RuntimeError(f"moe_w2 CPU experts: top-{_tk} routing exceeds "
                           f"the engine's {_KMAX} routes per token")
    _KCAP = max(8, _tk)
    # decode steps above _TCAP tokens skip the CPU / helper path; under full
    # FP4 their misses then run on the 2-bit host base (wrong precision,
    # M4g 12-22: STEP_T=64 b64 "900 tok/s" free-run match 6-9 vs 30-48)
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
    if _FULL and moe_w2_cubit._PREFILL_T > _TCAP:
        raise RuntimeError(
            f"moe_w2 CPU experts: decode steps up to VLLM_MOE_W2_PREFILL_T="
            f"{moe_w2_cubit._PREFILL_T} tokens (launcher STEP_T) exceed the "
            f"CPU/helper job cap of {_TCAP}; full FP4 misses past it would "
            f"run on the 2-bit base. Use STEP_T <= {_TCAP}")
    try:
        from vllm.model_executor.layers.quantization.utils import (
            moe_w2_cubit, moe_w2_ep)
        keys = sorted(k for k, st in moe_w2_cubit._LAYERS.items()
                      if st.get("base"))
        if not keys:
            return
        if not _FULL and _all_resident(btier, keys,
                                       int(moe_w2_cubit._LAYERS[keys[0]]["E"])):
            return
        if _FULL and os.getenv("VLLM_MOE_W2_CPU_FORCE", "0") != "1":
            # full FP4 has no DIRECT path for a decode miss, so the pool must
            # actually hold every own expert (fetched and verified here), not
            # merely have room for them
            from vllm.model_executor.layers.quantization.utils import (
                moe_w2_delta)
            t4 = moe_w2_delta._TIER
            try:
                all_res = t4 is not None and t4.warm_all_if_fits()
            except Exception as e:  # noqa: BLE001 - optimization only: arm
                logger.warning("moe_w2 full FP4 all-resident check failed "
                               "(CPU experts stay armed): %s", e)
                all_res = False
            if all_res:
                logger.info("moe_w2 CPU experts: not armed - every own expert "
                            "is FP4-resident on the GPU "
                            "(VLLM_MOE_W2_CPU_FORCE=1 to arm)")
                return
        st = moe_w2_cubit._LAYERS[keys[0]]
        H, I = st["K13"], st["K2"]
        assert st["N13"] == 2 * I and st["N2"] == H
        assert st["off_s13"] == st["N13"] * H // 4
        lim = st.get("swiglu_limit")
        host = []
        files = getattr(btier._store, "cpu_layout", None)
        src = btier
        offs = (st["off_s13"], st["off_c2"], st["off_s2"])
        if _FULL:
            from vllm.model_executor.layers.quantization.utils import (
                moe_w2_delta)
            src = moe_w2_delta._TIER
            if src is None or "off4_s13" not in st:
                raise RuntimeError("VLLM_MOE_W2_FP4_FULL: no FP4 tier")
            offs = (st["off4_s13"], st["off4_c2"], st["off4_s2"])
            files = None
        # With planes files (RAM_GB) the DIRECT share reads only PINNED rows:
        # the split kernel offers the link pinned misses only (rmap >= 0);
        # cold experts always go to the CPU (it reads them from the files).
        cold = {}
        rmaps = []
        # tensor parallel: compact own-expert rows (expert e at row e // W,
        # -1 = another rank's expert); the CPU addresses them by row_div,
        # the DIRECT share through the same row map as planes files
        brm = (getattr(btier._store, "_rowmaps", None) or {}
               if files is None and not _FULL else {})
        compact = bool(brm) and all(k in brm for k in keys)
        if brm and not compact:
            raise RuntimeError("moe_w2 CPU: some base layers compact, some not")
        W = moe_w2_ep.ids()[0] if compact else 1
        for k in keys:
            if files is not None:
                p, rmap, fds = files(k)
                cold[k] = (rmap, fds)
                rmaps.append(torch.from_numpy(rmap.astype("int32")))
            elif _FULL:
                p = src.host_rows_ptr(k)
            elif compact:
                rm = brm[k]
                if W < 2 or any(rm[e] != (e // W if e % W == moe_w2_ep.ids()[1]
                                          else -1) for e in range(len(rm))):
                    raise RuntimeError(f"layer {k}: compact rows are not the "
                                       "e % W ownership layout")
                rmaps.append(torch.tensor(rm, dtype=torch.int32))
                p = btier.host_rows_ptr(k)
            else:
                p = btier.direct_host_ptr(k)
            if not p:
                raise RuntimeError(f"layer {k}: no pinned slot-layout host rows")
            host.append(p)
        n = len(keys)
        # M0 (VLLM_MOE_W2_HELPER_PROC): blocks a helper daemon reads live in
        # its shared arena (pinned the same way)
        from vllm.model_executor.layers.quantization.utils import (
            moe_w2_helper_proc as _hp)
        i32 = torch.int32
        _S.hdr = _hp.pinned((n, _HDR), i32, "hdr")
        _S.glob = _hp.pinned((8,), torch.int64, "glob")
        _S.ids = _hp.pinned((n, _TCAP * _KCAP), i32, "ids")
        _S.w = _hp.pinned((n, _TCAP * _KCAP), torch.float32, "w")
        _S.msk = _hp.pinned((n, _TCAP * _KCAP), i32, "msk")
        _S.x = _hp.pinned((n, _TCAP, H), torch.bfloat16, "x")
        _S.y = _hp.pinned((n, _TCAP, H), torch.float32, "y")
        _S.seq = torch.zeros(1, dtype=torch.int32, device=btier.dev)
        # per layer: CPU routes of the current call (_req_kernel), read by
        # ring / wait / add to skip a layer with nothing for the CPU
        _S.n_cpu = torch.zeros(n, dtype=torch.int32, device=btier.dev)
        _S.rstat = torch.zeros(8, dtype=torch.int64, device=btier.dev)
        _S.err = torch.zeros(1, dtype=torch.int32, device=btier.dev)
        _S.wait = torch.zeros(2, dtype=torch.int64, device=btier.dev)
        _S.E = int(st["E"])
        _S.cpu_rows = torch.zeros((n, _S.E), dtype=torch.int32,
                                  device=btier.dev)
        _S.rmap = (torch.stack(rmaps).to(btier.dev)
                   if (files is not None or compact) and _SPLIT else None)
        _S.key_idx = {k: i for i, k in enumerate(keys)}
        _S.first_key = keys[0]
        _S.H = H
        # Leave cores/16 (1..4) for vLLM's own threads. On an 8-core EPYC
        # 7F32 (rome, GSM8K c8) 7 threads beat 4 by 29%; on a 64-core
        # Genoa 60 beat 48
        pc = _physical_cores()
        from vllm.model_executor.layers.quantization.utils import moe_w2_ep
        thr = int(os.getenv("VLLM_MOE_W2_CPU_THREADS",
                            str(max(1, (pc - max(1, min(4, pc // 16)))
                                    // moe_w2_ep.tp_ids()[0]))))
        _S.lib = _build()
        hp = (ctypes.c_uint64 * n)(*host)
        # VLLM_MOE_W2_CPU_PIN=1: one engine thread per physical core, from
        # the top. Off by default: on p32 it cost 13% at concurrency 1
        # (80 -> 70 tok/s) and gained 5% at 8 (vLLM's own threads compete)
        # Under TP every rank takes its own block of cores (rank 0 the top)
        pool = _pool_cpus()
        cores = pool if pool is not None else _core_cpus()
        # (TP rank, also with the experts sliced instead of owned)
        w, r = moe_w2_ep.tp_ids()
        hi = len(cores) - r * thr
        pin = (cores[hi - thr:hi] if (pool is not None or os.getenv(
                   "VLLM_MOE_W2_CPU_PIN", "0") == "1") and hi - thr >= 0
               else [-1] * thr)
        cp = (ctypes.c_int * thr)(*pin)
        from vllm.model_executor.layers.quantization.utils import moe_w2_helper
        vq = moe_w2_cubit.vq_enabled()
        hybrid = moe_w2_helper.enabled() and moe_w2_helper.warm_gb() > 0
        if vq and moe_w2_helper.enabled() and not hybrid:
            raise RuntimeError("VLLM_MOE_W2_VQ: the helper GPU cannot decode "
                               "vector codes; use the CPU experts")
        if moe_w2_helper.enabled() and not hybrid:
            hlp = moe_w2_helper.Helper(
                _S, host, int(btier.slot_bytes), st["off_s13"], st["off_c2"],
                st["off_s2"], H, I, int(st["E"]), _KCAP, _TCAP,
                float(lim) if lim is not None else None)
            ex = (ctypes.c_uint64 * len(hlp.execs))(*hlp.execs)
            bk = (ctypes.c_int * len(hlp.bucket_of))(*hlp.bucket_of)
            _S.helper = hlp
            _S.eng = _S.lib.w2e_create_gpu(
                n, _S.hdr.data_ptr(), _S.glob.data_ptr(), hlp.ctx,
                hlp.stream.cuda_stream, ex, len(hlp.buckets), bk)
            if not _S.eng:
                raise RuntimeError("helper GPU engine: libcuda symbols missing")
            _S.armed = True
            return
        _S.neg = torch.full((int(st["E"]),), -1, dtype=torch.int32,
                            device=btier.dev)
        _S.eng = _S.lib.w2e_create(
            n, hp, int(src.slot_bytes), offs[0], offs[1], offs[2],
            H, I, _KCAP, int(st["E"]),
            float(lim) if lim is not None else float("inf"), thr,
            _S.hdr.data_ptr(), _S.glob.data_ptr(), _S.ids.data_ptr(),
            _S.w.data_ptr(), _S.msk.data_ptr(), _S.x.data_ptr(),
            _S.y.data_ptr(), cp)
        if compact:
            if _S.lib.w2e_row_div(_S.eng, W):
                raise RuntimeError("w2e_row_div refused")
            logger.info("moe_w2 CPU: compact own-expert base rows (expert e "
                        "at row e / %d)", W)
        if cold:
            drop = int(getattr(btier._store, "drop", False))
            # I/O threads overlap the cold reads with the hot experts' compute
            n_io = int(os.getenv("VLLM_MOE_W2_COLD_IO", "8"))
            _S.cold = cold      # rowmaps stay alive for the engine
            for i, k in enumerate(keys):
                rmap, fds = cold[k]
                rc = _S.lib.w2e_cold(_S.eng, i, rmap.ctypes.data,
                                     (ctypes.c_int * 4)(*fds), drop, n_io)
                if rc:
                    raise RuntimeError(f"w2e_cold layer {k}: rc {rc}")
            if os.getenv("VLLM_MOE_W2_COLD_HINT", "0") == "1":
                _S.hhdr = torch.zeros((n, _HDR), dtype=torch.int32,
                                      pin_memory=True)
                _S.hids = torch.zeros((n, _HINT_MAX), dtype=torch.int32,
                                      pin_memory=True)
                _S.hseq = torch.zeros(1, dtype=torch.int32, device=btier.dev)
                if _S.lib.w2e_hint(_S.eng, _S.hhdr.data_ptr(),
                                   _S.hids.data_ptr(), _HINT_MAX, n_io):
                    raise RuntimeError("w2e_hint failed")
        if _FULL:
            if _S.lib.w2e_fp4(_S.eng):
                raise RuntimeError("w2e_fp4 refused")
            if moe_w2_ep.active() and _S.lib.w2e_row_div(_S.eng, moe_w2_ep.ids()[0]):
                raise RuntimeError("w2e_row_div refused")
            if _PF_MODE == "slice":
                if _S.lib.w2e_pf(_S.eng, 0, None, None, 0):
                    raise RuntimeError("w2e_pf refused")
                logger.info("moe_w2 CPU: static row-slice split (no prefetch)")
            elif _PF:
                _S.hhdr = torch.zeros((n, _HDR), dtype=torch.int32,
                                      pin_memory=True)
                _S.hids = torch.full((n, _HINT_MAX), -1, dtype=torch.int32,
                                     pin_memory=True)
                _S.hseq = torch.zeros(1, dtype=torch.int32, device=btier.dev)
                rank = moe_w2_ep.ids()[1] if moe_w2_ep.active() else 0
                if _S.lib.w2e_pf(_S.eng, rank, _S.hhdr.data_ptr(),
                                 _S.hids.data_ptr(), _HINT_MAX):
                    raise RuntimeError("w2e_pf refused")
                logger.info("moe_w2 CPU: cache prefetch on (router "
                            "lookahead, rank %d)", rank)
        elif vq:
            tab, cs = _vq_table()
            _S.vq_tab = tab
            rc = _S.lib.w2e_vq(_S.eng, tab.ctypes.data, tab.shape[0], cs)
            if rc:
                _S.lib.w2e_destroy(_S.eng)
                _S.eng = None
                raise RuntimeError(f"VLLM_MOE_W2_VQ: CPU engine refused the "
                                   f"table (rc {rc}, H={H} I={I})")
        if hybrid:
            try:
                _arm_helper(btier, keys, st, H, I, lim, vq)
            except Exception as e:  # noqa: BLE001 - keep the CPU experts
                logger.warning("moe_w2 helper GPU disabled (CPU experts "
                               "stay on): %s", e)
                _S.g_eng = _S.g_dyn = _S.g_cnt = None
                _S.g_split = False
        _S.armed = True
        logger.info("moe_w2 CPU experts armed (%s%s): %d layers, %d threads, "
                    "H=%d I=%d, swiglu limit %s, PCIe share: up to %d "
                    "missed experts per layer (frac %.3f of missed routes), "
                    "pinned to CPUs %s", _S.lib.w2e_isa().decode(),
                    ", FP4 rows" if _FULL else ", vector codes" if vq else "",
                    n, thr,
                    H, I, lim, _PCIE, _FRAC,
                    f"{pin[0]}..{pin[-1]}" if pin[0] >= 0 else "none")
        from vllm.model_executor.layers.quantization.utils import tandem_stats
        tandem_stats.start(btier, {
            "isa": _S.lib.w2e_isa().decode(), "threads": thr,
            "gpu_cache": f"{btier.n_slots} experts",
            "model": os.path.basename(os.getenv("VLLM_TANDEM_MODEL", "").rstrip("/")),
            "shape": os.getenv("VLLM_TANDEM_SHAPE", "")})
    except Exception as e:  # noqa: BLE001 - optional feature, never kill boot
        if os.getenv("VLLM_MOE_W2_BASE_FILES", "0") == "1" or _FULL:
            # ... except over the planes-file tier or full FP4: the GPU cannot
            # read the cold rows (full FP4 has no DIRECT path), so serving on
            # would drop every cold expert (AO1215: a failed arm ran on)
            raise RuntimeError(f"moe_w2 CPU experts (required by "
                               f"{'full FP4' if _FULL else 'VLLM_MOE_W2_BASE_FILES'}"
                               f") failed: {e}") from e
        logger.warning("moe_w2 CPU experts disabled: %s", e)


def _arm_helper(btier, keys, st, H, I, lim, vq) -> None:
    """Warm-set helper GPU next to the CPU engine: its own pinned mask, y
    and doorbell; x / ids / w are shared with the CPU's blocks."""
    import numpy as np

    from vllm.model_executor.layers.quantization.utils import (
        moe_w2_cubit, moe_w2_ep, moe_w2_helper)
    from vllm.model_executor.layers.quantization.utils import (
        moe_w2_helper_proc as hproc)
    proc = hproc.enabled()
    rocm = moe_w2_helper.rocm()
    if rocm and not _FULL:
        raise RuntimeError("VLLM_MOE_W2_HELPER_ROCM (standalone helper "
                           "daemon): full FP4 only (VLLM_MOE_W2_FP4_FULL)")
    tw, tr = moe_w2_ep.tp_ids()
    if rocm and moe_w2_ep.active():
        raise RuntimeError("VLLM_MOE_W2_HELPER_ROCM: tensor parallel needs "
                           "sliced experts (SPLIT=tp, VLLM_MOE_W2_EP=0)")
    n, E, sb = len(keys), int(st["E"]), int(btier.slot_bytes)
    # HF1207 full FP4: the helper holds FP4 tier rows (the main GPU's misses
    # are FP4 pool misses) and skips the FP4 pool's share of the ranking
    rows_tier, offs, tier = btier, (st["off_s13"], st["off_c2"],
                                    st["off_s2"]), "w2"
    if _FULL:
        from vllm.model_executor.layers.quantization.utils import (
            moe_w2_delta)
        rows_tier = moe_w2_delta._TIER
        if rows_tier is None or "off4_s13" not in st:
            raise RuntimeError("helper GPU with full FP4: no FP4 tier")
        if moe_w2_helper.dynamic():
            raise RuntimeError("helper GPU with full FP4: HELPER_SPLIT=dyn "
                               "is not supported yet; use slice or alt")
        sb = int(rows_tier.slot_bytes)
        offs = (st["off4_s13"], st["off4_c2"], st["off4_s2"])
        tier = "w4"
    skip = int(os.getenv("VLLM_MOE_W2_HELPER_SKIP", str(rows_tier.n_slots)))
    from vllm.model_executor.layers.quantization.utils import (
        moe_w2_copies, moe_w2_homes)
    homes = (moe_w2_homes.plan(E, sb, rows_tier.n_slots)
             if moe_w2_homes.enabled() else None)
    if homes is not None:
        skip = homes.n_main
    # tensor parallel (moe_w2_ep): every rank runs its own helper on the
    # shared helper GPU over its own experts only; the rank's EP fallback
    # (the weight-0 target of other ranks' routes) stays on the main GPU
    ep_fb = None
    allow = None
    devs = moe_w2_helper.devices()
    G = len(devs)
    if not G:
        raise RuntimeError(f"no helper card for tensor-parallel rank {tr}: "
                           f"list at least {tw}")
    K = moe_w2_helper.scale()
    if K > 1 and (not (proc and rocm) or moe_w2_helper.split_mode() or _PDYN
                  or os.getenv("VLLM_MOE_W2_HELPER_FAKE", "") == "alias"):
        raise RuntimeError("VLLM_MOE_W2_HELPER_SCALE: helper daemons, slice "
                           "split, no dynamic cache, not HELPER_FAKE=alias")
    if G > 1 and moe_w2_helper.dynamic():
        raise RuntimeError("helper group (several helper GPUs): "
                           "HELPER_SPLIT=dyn is not supported yet; use alt "
                           "or slice")
    if moe_w2_ep.active():
        if not moe_w2_helper.split_mode():
            raise RuntimeError("helper GPU with tensor parallel needs "
                               "VLLM_MOE_W2_HELPER_SPLIT=alt or dyn")
        ep_fb = {k: int(moe_w2_ep.tables(k, E, "cpu")[1]) for k in keys}
        allow = (lambda li, ei: moe_w2_ep.local(ei) and ei != ep_fb[li])
    sets = moe_w2_helper.warm_sets(keys, E, sb, skip, allow)
    if homes is not None:
        for i, k in enumerate(keys):
            h = (homes.of(k) == moe_w2_homes.HELPER).nonzero().flatten()
            if sorted(sets[i]) != h.tolist():
                raise RuntimeError(f"moe_w2 homes: layer {k}: the helper "
                                   "cards' experts are not the planned ones")
    _S.g_split = moe_w2_helper.split_mode()
    # MIN_T in the alt split sends the helper's small calls to the CPU: only
    # safe when the CPU still holds those experts and nothing routes them
    # over the link (the main GPU drops them)
    _S.hmin = _HMIN
    if _S.g_split and (not _FULL or os.getenv(
            "VLLM_MOE_W2_HELPER_RAM_SKIP", "1") == "1"):
        _S.hmin = 1
    store = rows_tier._store

    def fetch(i, ids):
        return store.rows_for([(keys[i], e) for e in ids])

    pin = dict(dtype=torch.int32, pin_memory=True)
    # per helper device: header block, doorbell, y (a group shares the mask)
    _S.g_hdr = hproc.pinned((G, n, _HDR), torch.int32, "g_hdr")
    _S.g_glob = hproc.pinned((G, 8), torch.int64, "g_glob")
    _S.g_msk = hproc.pinned((n, _TCAP * _KCAP), torch.int32, "g_msk")
    _S.g_y = hproc.pinned((G, n, _TCAP, H), torch.float16 if _Y16 and proc
                          and rocm else torch.float32, "g_y")
    _S.g_wait = torch.zeros(2, dtype=torch.int64, device=btier.dev)
    _S.g_n = torch.zeros(n, dtype=torch.int32, device=btier.dev)
    own = torch.zeros((n, E), **pin)
    for i, ids in enumerate(sets):
        if ids:
            own[i, torch.tensor(ids)] = 1
    _S.g_own = own
    # fixed ownership (slice, alt): this copy serves every call (a dynamic
    # helper re-copies per call)
    _S.g_snap = own.to(btier.dev)
    # fallback for the helper's dropped routes: the layer's top-ranked
    # expert outside the start set; never handed to the helper
    rank = moe_w2_helper.ranking(keys, E)
    offs_l = None
    if _OFF:
        if len(_OFF) != G or _S.g_split or _PDYN or moe_w2_ep.active():
            raise RuntimeError("VLLM_MOE_W2_HELPER_OFF: one count per helper "
                               "card, slice split, no dynamic cache, TP1")
        # per layer: the top sum(k) experts dealt to cards in proportion to k
        # (HELPER_SCALE: to all K x G cards)
        cnt = _OFF * K
        offs_l = []
        off = torch.zeros((n, E), dtype=torch.int32)
        for i, k in enumerate(keys):
            per = [[] for _ in cnt]
            held = set(sets[i])
            for e in [e for e in rank[k] if e not in held][:sum(cnt)]:
                g = min((g for g in range(len(cnt)) if len(per[g]) < cnt[g]),
                        key=lambda g: (len(per[g]) + 1) / cnt[g])
                per[g].append(int(e))
                off[i, e] = g + 1
            offs_l.append(per)
        _S.g_offd = off.to(btier.dev)
        ar = torch.arange(E, dtype=torch.int32, device=btier.dev)
        _S.g_offmap = torch.where(_S.g_offd == 0, ar, torch.full_like(ar, -1))
    fb = []
    for i, k in enumerate(keys):
        held = set(sets[i])
        if offs_l is not None:
            held |= set(sum(offs_l[i], []))
        fb.append(ep_fb[k] if ep_fb is not None else
                  next((e for e in rank[k] if e not in held), 0))
    _S.g_fb = torch.tensor(fb, dtype=torch.int32, device=btier.dev)
    dyn = moe_w2_helper.dynamic()
    if dyn or _PDYN:
        _S.g_cnt = torch.zeros((n, E), dtype=torch.int32, device=btier.dev)
    raw = (np.fromfile(os.environ["VLLM_MOE_W2_VQ"], dtype=np.uint8)
           if vq and tier != "w4" else None)   # FP4 rows need no VQ table
    # HF1207f: the helper stores y into the main GPU over P2P (fused
    # combine); the add then reads local memory instead of the pinned block
    p2p = os.getenv("VLLM_MOE_W2_HELPER_P2P", "1") == "1" and not proc
    if proc and (dyn or _S.g_split and _HPRE
                 and os.getenv("VLLM_MOE_W2_HELPER_RAM_SKIP", "1") == "1"):
        raise RuntimeError("helper process (M0): HELPER_SPLIT=dyn and the "
                           "alt split's RAM skip are not supported; use "
                           "slice, or alt with VLLM_MOE_W2_HELPER_RAM_SKIP=0")
    yd = (torch.zeros((G, n, _TCAP, H), dtype=torch.float32,
                      device=btier.dev) if p2p else None)
    parts = moe_w2_helper.partition(sets, keys, E,
                                    moe_w2_helper.warm_gbs() * K)
    # M5: the ownership rows name the card (1-based), so the join reads only
    # the y rows of cards that had routes of a token. Fixed slice only.
    # VLLM_MOE_W2_HELPER_TOKMASK=0: read every card's rows
    if (proc and rocm and not _S.g_split and not _PDYN and not dyn
            and len(parts) <= 31
            and os.getenv("VLLM_MOE_W2_HELPER_FAKE", "") != "alias"
            and os.getenv("VLLM_MOE_W2_HELPER_TOKMASK", "1") == "1"):
        for v, p in enumerate(parts):
            for i in range(n):
                if p[i]:
                    own[i, torch.tensor(p[i])] = v + 1
        _S.g_snap = own.to(btier.dev)
        _S.g_tm = torch.zeros((n, _TCAP), dtype=torch.int32, device=btier.dev)
    if _OFF_HELD:
        if not (proc and rocm) or _S.g_split or _PDYN or dyn or (
                moe_w2_ep.active()):
            raise RuntimeError("VLLM_MOE_W2_HELPER_OFF=held: ROCm helper "
                               "daemons, slice split, no dynamic cache, no EP")
        # the ownership rows themselves (the drop table and the helper's);
        # live: nothing leaves the main GPU before the first plan
        _S.g_offd = (torch.zeros_like(_S.g_snap) if _OFF_LIVE
                     else _S.g_snap)
        ar = torch.arange(E, dtype=torch.int32, device=btier.dev)
        _S.g_offmap = torch.where(_S.g_offd == 0, ar, torch.full_like(ar, -1))
        logger.info("moe_w2 helper: load-based routing, calls of %d+ tokens "
                    "leave all %d helper-held experts to the helpers",
                    _OFF_T, sum(len(s) for s in sets))
        if _OFF_LIVE:
            if not rows_tier._async_fill():
                raise RuntimeError("VLLM_MOE_W2_HELPER_OFF=live needs the "
                                   "FP4 tier's stream-ordered fills")
            rows_tier.set_offload(_LiveOff(keys, own != 0, _OFF_LIVE))
            logger.info("moe_w2 helper: live list, the %d most used experts "
                        "of the main pool stay on the main GPU", _OFF_LIVE)
    # M5: experts on no helper card should stay in the main pool
    if rocm and _FULL:
        held = own.bool()
        if _S.g_offd is not None:
            held = held | (_S.g_offd.cpu() != 0)
        sole = ~held
        top = int(os.getenv("VLLM_MOE_W2_HELPER_SOLE_TOP", "0"))
        if top > 0:
            # test: keep only the ranking's first N, as if the cards held all
            # other experts (the pool of an 8-card box, with correct output)
            sole = torch.zeros_like(held)
            pos = {k: i for i, k in enumerate(keys)}
            for _c, li, ei in moe_w2_helper._rank_entries(keys, E)[:top]:
                sole[pos[li], ei] = True
        rows_tier.set_sole(keys, sole)
    if K > 1:
        # real card g plays card g + G * (layer % K): no card is always the
        # one with the hottest share
        vc = [[g + G * (i % K) for i in range(n)] for g in range(G)]
        parts = [[parts[vc[g][i]][i] for i in range(n)] for g in range(G)]
        if offs_l is not None:
            offs_l = [[offs_l[i][vc[g][i]] for g in range(G)]
                      for i in range(n)]
        logger.warning("moe_w2 cpu: HELPER_SCALE=%d - WRONG OUTPUT, speed "
                       "projection only: %d helper cards stand for %d "
                       "(%d experts dealt, %d held here)", K, G, G * K,
                       sum(len(s) for s in sets),
                       sum(len(s) for p in parts for s in p))
    if offs_l is not None:
        # the copies join each card's rows (on top of HELPER_GB)
        parts = [[sorted(set(parts[g][i]) | set(offs_l[i][g]))
                  for i in range(n)] for g in range(G)]
    # Speed-only projections (WRONG OUTPUT, M4f): VLLM_MOE_W2_HELPER_FAKE=
    #   noop  - the helpers get their jobs but compute nothing (y = 0): a
    #           near-free helper with the real doorbell / link / join;
    #   alias - every expert no card holds is served by a stand-in row of
    #           one card (dealt by HELPER_GB): the CPU's share moves to the
    #           helpers, as with enough cards to hold every expert.
    fake = os.getenv("VLLM_MOE_W2_HELPER_FAKE", "")
    alias = [[[] for _ in range(n)] for _ in range(G)]
    if fake == "alias":
        if not proc or not rocm or _S.g_split or _PDYN:
            raise RuntimeError("VLLM_MOE_W2_HELPER_FAKE=alias: helper "
                               "daemons, slice split, no dynamic cache")
        gbs = [float(x) for x in moe_w2_helper.warm_gbs()][:G] or [1.0] * G
        gbs += [gbs[-1]] * (G - len(gbs))
        for i in range(n):
            held = set().union(*[set(parts[g][i]) for g in range(G)])
            for e in range(E):
                if e in held:
                    continue
                g = min(range(G), key=lambda g: (len(alias[g][i]) + 1) / gbs[g])
                alias[g][i].append(e)
                own[i, e] = 1
        _S.g_snap = own.to(btier.dev)
        logger.warning("moe_w2 cpu: HELPER_FAKE=alias - WRONG OUTPUT, speed "
                       "projection only (%d aliased experts per card)",
                       sum(len(a) for a in alias[0]))
    elif fake == "noop":
        logger.warning("moe_w2 cpu: HELPER_FAKE=noop - WRONG OUTPUT, the "
                       "helpers compute nothing (speed projection only)")
    elif fake:
        raise RuntimeError(f"VLLM_MOE_W2_HELPER_FAKE={fake!r}: noop|alias")
    _S.helpers, _S.g_engs, ya, via = [], [], [], []
    if _HPF:
        if not (proc and rocm) or _S.g_split or _PDYN or dyn or (
                moe_w2_ep.active()):
            raise RuntimeError("VLLM_MOE_W2_HELPER_PF=1: ROCm helper daemons,"
                               " slice split, no dynamic cache, no EP")
        _S.pf = _PromptHelpers(btier.dev, H, E, G)
        rows_tier.set_prompt_held(keys, own != 0)
        logger.info("moe_w2 helper: prompt chunks of up to %d tokens leave "
                    "the experts missing on the main GPU to the helper cards",
                    _HPF_ROWS)
    if proc:
        # M3 (rocm): the daemon reads its experts from the checkpoint, so no
        # row staging area
        stage = hproc.arena().alloc("stage", (1, 1) if rocm else (32, sb),
                                    torch.uint8)
        cfg = dict(sb=sb, offs=[int(o) for o in offs], H=int(H), I=int(I),
                   E=E, kcap=_KCAP, tcap=_TCAP,
                   lim=float(lim) if lim is not None else None,
                   vq=raw is not None, tier=tier)
        if rocm:
            cfg.update(
                ckpt=moe_w2_cubit._FP4_FULL, tp=(tw, tr),
                # the add reads only flagged rows: cards skip the others
                tm=_S.g_tm is not None,
                lidx=[int(moe_w2_cubit.FP4_FULL_LIDX.get(k, k)) for k in keys],
                # M3: graph self-ack + zero-copy blocks (0 / 0: stream-write
                # ack, copies in and out)
                ack=int(os.getenv("VLLM_MOE_W2_HELPER_ACK", "1")),
                zc=int(os.getenv("VLLM_MOE_W2_HELPER_ZC", "-1")),
                cpu=int(os.getenv("VLLM_MOE_W2_HELPER_CPU", "-1")))
        rb = wb = None
        if homes is not None and moe_w2_copies.count() > 0:
            rb = hproc.pinned((G, sb), torch.uint8, "rb")
            if moe_w2_copies.swap_rate() > 0:
                wb = hproc.pinned((G, sb), torch.uint8, "wb")
        for g, dev in enumerate(devs):
            pr = hproc.start(int(dev), dict(cfg, g=g, noop=fake == "noop",
                                            alias=alias[g]),
                             # (noop computes nothing: nothing to load)
                             [[] if rocm and fake == "noop" else
                              [int(e) for e in s] for s in parts[g]],
                             fetch, stage)
            ya.append([_S.g_y[g][i].data_ptr() for i in range(n)])
            via.append(f"host (daemon pid {pr.info['pid']}, {pr.info['kind']}"
                       f", {pr.info['held']} experts)")
            _S.g_engs.append(pr)
        if rb is not None:
            if not rows_tier._async_fill():
                raise RuntimeError("VLLM_MOE_W2_HOT_COPIES needs the FP4 "
                                   "tier's stream-ordered fills")
            rows_tier._copies = moe_w2_copies.Copies(
                rows_tier, keys, homes, parts, _S.g_engs, rb,
                (2 * int(I), int(H), int(H), int(I)), wb, own, _S.g_snap,
                _S.g_fb)
            logger.info("moe_w2 copies: %d main slots follow the traffic "
                        "(copies of busy experts, memory %.0f s)",
                        rows_tier.n_slots - homes.n_main, moe_w2_copies._TAU)
    for g, dev in enumerate([] if proc else devs):
        hlp = moe_w2_helper.Helper(
            _S, None, sb, offs[0], offs[1], offs[2], H, I, E,
            _KCAP, _TCAP, float(lim) if lim is not None else None,
            sets=parts[g], fetch=fetch, msk=_S.g_msk, y=_S.g_y[g], vq=raw,
            pool_rows=int(moe_w2_helper.warm_gb() * 2**30 // sb) if dyn
            else 0, tier=tier, y_peer=yd[g] if yd is not None else None,
            dev=dev)
        yb = hlp.y_peer if hlp.y_peer is not None else _S.g_y[g]
        ya.append([yb[i].data_ptr() for i in range(n)])
        via.append("P2P" if hlp.y_peer is not None else "host")
        ex = (ctypes.c_uint64 * len(hlp.execs))(*hlp.execs)
        bk = (ctypes.c_int * len(hlp.bucket_of))(*hlp.bucket_of)
        eng = _S.lib.w2e_create_gpu(
            n, _S.g_hdr[g].data_ptr(), _S.g_glob[g].data_ptr(), hlp.ctx,
            hlp.stream.cuda_stream, ex, len(hlp.buckets), bk)
        if not eng:
            raise RuntimeError("helper GPU engine: libcuda symbols missing")
        _S.helpers.append(hlp)
        _S.g_engs.append(eng)
    if proc:
        hlp, _S.helper, _S.g_eng = None, None, _S.g_engs[0]
    else:
        hlp, _S.helper, _S.g_eng = (_S.helpers[0], _S.helpers[0],
                                    _S.g_engs[0])
    _S.g_G = G
    # per layer the y address of every device (the group add reads them)
    _S.g_ya = torch.tensor([[ya[g][i] for g in range(G)] * K
                            for i in range(n)],
                           dtype=torch.int64, device=btier.dev)
    _S.g_yd = (yd if G == 1 and hlp is not None and hlp.y_peer is not None
               else None)
    if _EARLY:
        if _S.g_tm is None:
            raise RuntimeError("VLLM_MOE_W2_HELPER_EARLY needs the per-token "
                               "card mask (ROCm daemons, slice split)")
        _S.g_yl = torch.zeros((G * K, _TCAP, H), dtype=torch.float32,
                              device=btier.dev)
        _S.g_yla = torch.tensor([_S.g_yl[d].data_ptr() for d in range(G * K)],
                                dtype=torch.int64, device=btier.dev)
        _S.g_side = torch.cuda.Stream(device=btier.dev)
        logger.info("moe_w2 helper: results of %d cards are fetched on a side "
                    "stream", G * K)
    # RG1208: with the alt split nothing asks RAM for a helper expert again
    # (every route to it goes to the helper), so its pinned row takes the
    # layer's next unpinned expert: RAM holds what no GPU holds. Needs the
    # helper prefill (helper_prefill, RG1208c) or prefill reads the helper's
    # experts from the files (RG1208a: TTFT 2.0 -> 3.1-4.8 s); with it W1
    # decode 35 -> 60 / 40 -> 71 tok/s, TTFT 2.0 -> 0.4 s.
    # VLLM_MOE_W2_HELPER_RAM_SKIP=0: pin by ranking only
    repin = ""
    if (_S.g_split and not dyn and hasattr(store, "repin")
            and os.getenv("VLLM_MOE_W2_HELPER_RAM_SKIP", "1") == "1"
            and _HPRE and not proc):
        for d in devs:
            torch.cuda.synchronize(d)
        freed = refilled = 0
        for i, k in enumerate(keys):
            f, r = store.repin(k, sets[i], [e for e in rank[k]
                                            if moe_w2_ep.local(e)])
            freed += f
            refilled += r
        if _S.rmap is not None:
            _S.rmap.copy_(torch.stack([
                torch.from_numpy(store._rowmap_np[k].astype("int32"))
                for k in keys]).to(btier.dev))
        repin = (f"; RAM rows of helper experts reused: {freed} freed, "
                 f"{refilled} refilled with unpinned experts")
    if dyn:
        _S.g_dyn = _DynHelper(btier, keys, hlp, fb)
    if _PDYN:
        if not (proc and rocm) or _S.g_split or not _FULL:
            raise RuntimeError("VLLM_MOE_W2_HELPER_DYN=1 needs the ROCm "
                               "helper daemons, full FP4 and the slice split")
        _S.g_pdyn = _ProcDyn(btier.dev, keys, parts, _S.g_engs)
    logger.info("moe_w2 helper warm set: %d experts %s (%.1f GiB), per "
                "layer %d..%d, y %s%s", sum(len(x) for x in sets),
                ("owned, every other of the top ranks (alt split)"
                 + (" as the start of a dynamic cache" if dyn else ""))
                if _S.g_split else f"after the top {skip}",
                sum(len(x) for x in sets) * sb / 2**30,
                min(len(x) for x in sets), max(len(x) for x in sets),
                "over P2P into the main GPU" if via == ["P2P"]
                else "via pinned host memory" if via == ["host"]
                else "via pinned host memory, helper process: " + "; ".join(via)
                if proc
                else "helper group " + " / ".join(
                    f"cuda:{d} {moe_w2_helper.warm_gbs()[g]:g} GiB "
                    f"{len(sum(parts[g], []))} experts y {via[g]}"
                    for g, d in enumerate(devs)), repin)


class _LiveOff:
    """HELPER_OFF=live:N. plan(): manager thread, host state only. flush():
    runner thread at a step boundary, on the forward stream, so the remap and
    request() of one call always read the same list."""

    def __init__(self, keys, held, n_keep: int, period: float = 0.1):
        self.keys = torch.tensor(list(keys), dtype=torch.long)
        self.held = held.cpu()
        self.n_keep = n_keep
        self.period = period
        self.t = 0.0
        self.next = None
        self.n = 0

    def plan(self, freq, mirror) -> None:
        import time
        now = time.monotonic()
        if not _S.serving or now - self.t < self.period:
            return
        self.t = now
        f = freq[self.keys].double()
        f = torch.where(mirror[self.keys] >= 0, f, torch.full_like(f, -1.0))
        k = min(self.n_keep, f.numel())
        stay = torch.zeros(f.numel(), dtype=torch.bool)
        stay[torch.topk(f.view(-1), k, sorted=False).indices] = True
        self.next = self.held & ~stay.view_as(self.held)

    def flush(self) -> None:
        off, self.next = self.next, None
        if off is None:
            return
        dev = _S.g_offd.device
        ar = torch.arange(off.shape[1], dtype=torch.int32).expand(off.shape)
        m = torch.where(off, torch.full_like(ar, -1), ar)
        _S.g_offd.copy_(off.to(torch.int32).pin_memory().to(
            dev, non_blocking=True))
        _S.g_offmap.copy_(m.contiguous().pin_memory().to(
            dev, non_blocking=True))
        self.n += 1
        if self.n in (1, 100, 1000):
            logger.info("moe_w2 helper: live list %d: %d of %d helper-held "
                        "experts leave the main GPU", self.n, int(off.sum()),
                        int(self.held.sum()))


def request(layer_key: int, x: torch.Tensor, topk_ids: torch.Tensor,
            topk_weights: torch.Tensor, btier, ftier=None) -> bool:
    """Decode MoE input (before the descriptor build): hand this layer's
    non-resident routes to the CPU. False when the layer is not served."""
    T = x.shape[0]
    i = _S.key_idx.get(layer_key)
    if not on() or T > _TCAP or i is None:
        return False
    top_k = topk_ids.shape[1]
    if top_k > _KCAP:
        raise RuntimeError(f"moe_w2 CPU experts: {top_k} routes per token "
                           f"> KCAP {_KCAP} (missed routes would be dropped)")
    H = x.shape[1]
    slot_row = _S.neg if _FULL else btier.slot_table[layer_key]
    frow = ftier.slot_table[layer_key] if ftier is not None else slot_row
    if _S.g_eng and not _S.g_split and _S.g_dyn is not None:
        # split mode took this call's snapshot in helper_own (the remap and
        # this request must see the same ownership); a fixed slice was
        # copied once at arm time
        _S.g_snap[i].copy_(_S.g_own[i], non_blocking=True)
    xc = x.contiguous()
    wskip = _SPLIT and _SKIP_W > 0 and T >= _SKIP_T
    _req_kernel[(T, triton.cdiv(H, 1024))](
        xc.view(torch.int16), topk_ids.contiguous(), topk_weights.contiguous(),
        slot_row, frow, _S.cpu_rows[i], _S.x[i].data_ptr(),
        _S.ids[i].data_ptr(), _S.w[i].data_ptr(), _S.msk[i].data_ptr(), H, T,
        top_k, _S.E, _PCIE if _PCIE > 0 else 1 << 20,
        0 if _FULL else int(_FRAC * 65536) if _FRAC > 0 else 1 << 20,
        _S.rmap[i] if _S.rmap is not None else slot_row,
        _S.g_snap[i] if _S.g_eng else slot_row,
        _S.g_msk[i].data_ptr() if _S.g_eng else 0,
        _S.g_hdr[0, i].data_ptr() if _S.g_eng else 0,
        _S.g_cnt[i] if _S.g_cnt is not None else slot_row,
        _SKIP_W if wskip else 0.0, _S.n_cpu[i:], _S.hmin,
        _S.g_n[i:] if _S.g_eng else _S.n_cpu[i:], _S.rstat,
        _S.g_offd[i] if _S.g_offd is not None else slot_row,
        _S.g_tm[i] if _S.g_tm is not None else slot_row,
        TM=_S.g_tm is not None, HAS_F=ftier is not None, SPLIT=_SPLIT, ROWMAP=_S.rmap is not None,
        HELP=bool(_S.g_eng), HALL=bool(_S.g_eng) and _S.g_split,
        OFF=_S.g_offd is not None and T >= _OFF_T,
        HOFF=_S.g_offd is not None and not _OFF_HELD,
        CNT=_S.g_cnt is not None, WSKIP=wskip,
        # R sized to this call's routes: the SPLIT ranking is O(R^2) in one
        # program (R = cap x 8 = 256 cost ~9% at 1 user)
        KCAP=_KCAP, R=triton.next_power_of_2(T * _KCAP),
        EP=triton.next_power_of_2(_S.E + 1),
        BLOCK=1024)
    _ring_kernel[(1,)](_S.seq, int(layer_key == _S.first_key),
                       _S.hdr[i].data_ptr(), _S.glob.data_ptr(), i, T,
                       _S.n_cpu[i:])
    if _S.g_eng:
        _gring_kernel[(1,)](_S.seq, _S.g_hdr[0, i].data_ptr(),
                            _S.g_glob.data_ptr(), i, T, _S.g_n[i:],
                            _S.g_hdr[0].numel(), G=_S.g_G)
        if _S.g_yl is not None:
            _fetch(i, T, H)
    return True


def hint(layer_key: int, pred: torch.Tensor) -> None:
    """In-graph (decode): the router-lookahead prediction of layer_key's
    experts ([T, K] i32), posted while the previous layer runs; the engine
    reads the predicted cold experts ahead (posix_fadvise WILLNEED)."""
    i = _S.key_idx.get(layer_key)
    if not on() or _S.hhdr is None or i is None:
        return
    n = pred.numel()
    if n > _HINT_MAX:
        return
    res = None
    if _PF:
        from vllm.model_executor.layers.quantization.utils import moe_w2_delta
        t = moe_w2_delta._TIER
        if t is not None:
            res = t.slot_table[layer_key]
    _hint_kernel[(1,)](pred.contiguous(), n, _S.hids[i].data_ptr(),
                       _S.hhdr[i].data_ptr(), _S.hseq,
                       res if res is not None else _S.hseq,
                       BLOCK=triton.next_power_of_2(_HINT_MAX),
                       RES=res is not None, num_warps=1)


def helper_split(layer_key: int, T: int) -> bool:
    """Alt split on for this decode call: the main GPU drops the helper's
    routes (moe_w2_helper.remap) and request() gets the full routing."""
    if (_S.g_offd is not None and _S.g_eng is not None and on()
            and _OFF_T <= T <= _TCAP and layer_key in _S.key_idx):
        return True     # M4 load balancing: the offload copies' routes
    return (_S.g_split and _S.g_eng is not None and on() and T <= _TCAP
            and layer_key in _S.key_idx)


# RG1208b: prefill-sized calls (T > _TCAP, eager) with the alt split also
# leave the helper's experts to the helper GPUs: each computes its experts
# for the whole chunk on a side stream while the main GPU runs the rest,
# so the main GPU never fetches a helper expert (with
# VLLM_MOE_W2_HELPER_RAM_SKIP those are no longer in RAM)
_HPRE = os.getenv("VLLM_MOE_W2_HELPER_PREFILL", "1") == "1"
# M3: decode calls under this many tokens keep the helper's routes on the
# CPU (slice and, M3n, alt split with HELPER_RAM_SKIP=0; the CPU holds every
# expert). A lone expert costs the
# V620 daemon ~80 us + the round trip vs ~60 us on epyc's CPU (12-20)
_HMIN = int(os.getenv("VLLM_MOE_W2_HELPER_MIN_T", "1"))


def helper_prefill(layer_key: int, T: int) -> bool:
    """Alt split on for this eager call above the decode cap: the main GPU
    drops the helper's routes, helper_prefill_start/join add them."""
    return (_HPRE and _S.g_split and _S.g_eng is not None and _S.helpers
            and _S.g_dyn is None and on() and T > _TCAP
            and layer_key in _S.key_idx
            and not torch.cuda.is_current_stream_capturing())


def helper_prefill_start(layer_key: int, x: torch.Tensor,
                         topk_ids: torch.Tensor,
                         topk_weights: torch.Tensor) -> None:
    """Hand the call's full routing to every helper device (async)."""
    i = _S.key_idx[layer_key]
    _S.hp_y = [h.prefill_start(i, x, topk_ids, topk_weights)
               for h in _S.helpers]


def helper_prefill_join(layer_key: int, out: torch.Tensor) -> None:
    """After the main GPU's unpermute: add the helpers' y (in place)."""
    ys, _S.hp_y = _S.hp_y, None
    acc = out.float()
    for h, y in zip(_S.helpers, ys):
        acc += h.prefill_join(y, out.device)
    out.copy_(acc)


# Prompt chunks on the helper daemons (ROCm, slice split): an expert that is
# not on the main GPU but on a helper card is computed there for the whole
# chunk, instead of being copied into the main pool. VLLM_MOE_W2_HELPER_PF=1.
_HPF = os.getenv("VLLM_MOE_W2_HELPER_PF", "0") == "1"
_HPF_ROWS = int(os.getenv("VLLM_MOE_W2_HELPER_PF_ROWS", "16384"))
_HPF_MIN = int(os.getenv("VLLM_MOE_W2_HELPER_PF_MIN_T", "0"))


class _PromptHelpers:
    """One chunk-layer at a time. The main GPU writes x / routes / the
    layer's owner row to shared pinned blocks; every daemon answers over its
    socket with the number of token rows it wrote (tokens ascending, y fp16);
    join adds them on the main GPU, card by card (fixed order)."""

    BLK = 2048

    def __init__(self, dev, H, E, G):
        from concurrent.futures import ThreadPoolExecutor

        from vllm.model_executor.layers.quantization.utils import (
            moe_w2_helper_proc as hproc)
        P = _HPF_ROWS
        self.dev, self.H, self.E, self.G = dev, H, E, G
        self.x = hproc.pinned((P, H), torch.bfloat16, "pf_x")
        self.ids = hproc.pinned((P * _KCAP,), torch.int32, "pf_ids")
        self.w = hproc.pinned((P * _KCAP,), torch.float32, "pf_w")
        self.own = hproc.pinned((E,), torch.int32, "pf_own")
        self.tok = hproc.pinned((G, P), torch.int32, "pf_tok")
        self.y = hproc.pinned((G, P, H), torch.float16, "pf_y")
        self.stage = torch.empty((self.BLK, H), dtype=torch.float16,
                                 device=dev)
        self.ex = ThreadPoolExecutor(G, thread_name_prefix="tandem-pf")
        self.fut = None
        self.cur = None     # (own [E] i32, fallback [1] i32) of this chunk
        self.n = self.rows = 0
        self.t_wait = 0.0

    def start(self, i, x, topk_ids, topk_weights, own):
        T, k = topk_ids.shape
        n = T * k
        self.x[:T].copy_(x, non_blocking=True)
        self.ids[:n].copy_(topk_ids.reshape(-1).to(torch.int32),
                           non_blocking=True)
        self.w[:n].copy_(topk_weights.reshape(-1).to(torch.float32),
                         non_blocking=True)
        self.own.copy_(own, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()

        def job(pr):
            # (also covers the last join's reads of tok / y: same stream)
            ev.synchronize()
            r = pr.request({"pf": [i, T, k]})
            if "m" not in r:
                raise RuntimeError(f"helper prompt job failed: {r}")
            return int(r["m"])
        self.fut = [self.ex.submit(job, pr) for pr in _S.g_engs]

    def join(self, out):
        import time
        from vllm.model_executor.layers.quantization.utils import (
            moe_w2_helper)
        acc = None
        fut, self.fut = self.fut, None
        for g, f in enumerate(fut):
            t0 = time.perf_counter()
            m = f.result()
            self.t_wait += time.perf_counter() - t0
            if not m:
                continue
            if acc is None:
                acc = out.float()
            tok = self.tok[g, :m].to(self.dev, non_blocking=True).long()
            # HELPER_SCALE=K (speed only): the traffic of K cards
            for _ in range(moe_w2_helper.scale()):
                for a in range(0, m, self.BLK):
                    b = min(a + self.BLK, m)
                    s = self.stage[:b - a]
                    s.copy_(self.y[g, a:b], non_blocking=True)
                    acc.index_add_(0, tok[a:b], s.float())
            self.rows += m
        if acc is not None:
            out.copy_(acc)
        self.n += 1
        if self.n % 400 == 0:
            logger.info("moe_w2 helper prompts: %d chunk-layers, %.0f token "
                        "rows back and %.1f ms wait for the cards per "
                        "chunk-layer (last 400)", self.n, self.rows / 400,
                        self.t_wait / 0.4)
            self.rows, self.t_wait = 0, 0.0


def prompt_start(layer_key: int, x, topk_ids, topk_weights, tier) -> bool:
    """Whole prompt chunk, before the main GPU's slices: hand the experts the
    main pool lacks to the helper cards that hold them. prompt_own() then
    gives the split, prompt_join() adds the cards' rows."""
    p = _S.pf
    T = x.shape[0]
    if T > _HPF_ROWS and tier is not None and tier._home is not None:
        raise RuntimeError(f"moe_w2 homes: a prompt chunk of {T} tokens is "
                           f"over VLLM_MOE_W2_HELPER_PF_ROWS={_HPF_ROWS}")
    if (p is None or tier is None or T <= max(_TCAP, _HPF_MIN)
            or T > _HPF_ROWS or not on() or layer_key not in _S.key_idx
            or topk_ids.shape[1] > _KCAP
            or torch.cuda.is_current_stream_capturing()):
        return False
    i = _S.key_idx[layer_key]
    own = ((_S.g_snap[i] != 0)
           & (tier.slot_table[layer_key] < 0)).to(torch.int32)
    p.cur = (own, _S.g_fb[i:i + 1])
    p.start(i, x, topk_ids, topk_weights, own)
    return True


def prompt_own():
    return _S.pf.cur if _S.pf is not None else None


def prompt_join(out: torch.Tensor) -> None:
    from vllm.model_executor.layers.quantization.utils import prefill_timers
    _S.pf.cur = None
    with prefill_timers.span("helper_join"):
        _S.pf.join(out)


def mark_serving() -> None:
    import time
    _S.serving = True
    _S.t_serve = time.monotonic()
    if _S.rstat is not None:
        _S.rstat.zero_()        # count served traffic only (not warmups)


def helper_owns(layer_key: int, e: int) -> bool:
    """Split mode (alt): expert e of layer_key is the helper's, so the main
    GPU never serves it (its warm start skips it too)."""
    i = _S.key_idx.get(layer_key) if _S.key_idx else None
    return (bool(_S.g_split) and _S.g_own is not None and i is not None
            and bool(_S.g_own[i, e]))


def helper_off_tables(layer_key: int):
    """M4 load balancing: (expert map [E] i32: e, or -1 for an offload copy;
    fallback 0-d i32) for the fused routing prep, or None outside it."""
    if _S.g_offmap is None or _S.g_split:
        return None
    i = _S.key_idx[layer_key]
    return _S.g_offmap[i], _S.g_fb[i]


def helper_own(layer_key: int):
    """Split mode, once per decode call before the remap: snapshot the
    helper's ownership row (host-written by _DynHelper) to the device ->
    (own [E] i32, fallback expert [1] i32); request() reads the same copy."""
    i = _S.key_idx[layer_key]
    if not _S.g_split:
        # M4 load balancing: the fixed offload row (request() reads it too)
        return _S.g_offd[i], _S.g_fb[i:i + 1]
    _S.g_snap[i].copy_(_S.g_own[i], non_blocking=True)
    return _S.g_snap[i], _S.g_fb[i:i + 1]


def rowmap(layer_key: int):
    """[E] i32 device pinned-row map of a planes-files layer (DIRECT reads
    host row rmap[e]; -1 = cold, always a CPU expert), else None."""
    return _S.rmap[_S.key_idx[layer_key]] if _S.rmap is not None else None


def cpu_row(layer_key: int):
    """[E] i32 device flags of the CPU's experts when the misses are split
    with the DIRECT path, else None (every miss on the CPU)."""
    return _S.cpu_rows[_S.key_idx[layer_key]] if _SPLIT else None


def _fetch(i: int, T: int, H: int) -> None:
    """HELPER_EARLY: fork the side stream at the request; join() joins it."""
    _S.g_side.wait_stream(torch.cuda.current_stream(_S.g_yl.device))
    with torch.cuda.stream(_S.g_side):
        for g in range(_S.g_G):
            _wait_kernel[(1,)](_S.seq, _S.g_hdr[g, i].data_ptr(), _S.err,
                               _S.g_wait, _S.g_n[i:], SPIN=_SPIN, CHK=True)
            _fetch_kernel[(T * (_S.g_yl.shape[0] // _S.g_G),
                           triton.cdiv(H, _FETCH_BLOCK))](
                _S.g_ya[i], _S.g_yl, _S.g_n[i:], _S.g_tm[i], T, H, g,
                _S.g_G, _TCAP, BLOCK=_FETCH_BLOCK,
                F16=_S.g_y.dtype == torch.float16, num_warps=1)


def join(layer_key: int, out: torch.Tensor) -> None:
    """After the layer's unpermute: wait for the CPU's ack, add its y."""
    i = _S.key_idx[layer_key]
    T, H = out.shape
    _wait_kernel[(1,)](_S.seq, _S.hdr[i].data_ptr(), _S.err, _S.wait,
                       _S.n_cpu[i:], SPIN=_SPIN, CHK=True)
    # y is read zero-copy from pinned host memory: latency-bound, so many
    # small programs keep more PCIe reads in flight (4090: T=1 8.3 -> 2.2 us,
    # T=4 29 -> 4.9 us vs BLOCK=1024; bit-identical). Skipped (no host read)
    # when the layer had no CPU routes
    _add_if_kernel[(T, triton.cdiv(H, _ZC_BLOCK))](
        out, _S.y[i].data_ptr(), _S.n_cpu[i:], H, BLOCK=_ZC_BLOCK,
        num_warps=1)
    if _S.g_eng and _S.g_yl is not None:
        torch.cuda.current_stream(out.device).wait_stream(_S.g_side)
        _add_multi_kernel[(T, triton.cdiv(H, 1024))](
            out, _S.g_yla, _S.g_n[i:], H, _S.g_tm[i], TM=True,
            G=_S.g_yl.shape[0], BLOCK=1024, F16=False, num_warps=4)
    elif _S.g_eng:
        for g in range(_S.g_G):
            _wait_kernel[(1,)](_S.seq, _S.g_hdr[g, i].data_ptr(), _S.err,
                               _S.g_wait, _S.g_n[i:], SPIN=_SPIN, CHK=True)
        nadd = _S.g_ya.shape[1]     # HELPER_SCALE: K reads per card
        f16 = _S.g_y.dtype == torch.float16
        if nadd == 1 and _S.g_tm is None and not f16:
            _add_if_kernel[(T, triton.cdiv(H, _HELPER_ADD_BLOCK))](
                out, (_S.g_yd if _S.g_yd is not None else _S.g_y)[0, i]
                .data_ptr(), _S.g_n[i:], H,
                BLOCK=_HELPER_ADD_BLOCK,
                num_warps=1 if _HELPER_ADD_BLOCK <= 256 else 4)
        else:
            _add_multi_kernel[(T, triton.cdiv(H, _HELPER_ADD_BLOCK))](
                out, _S.g_ya[i], _S.g_n[i:], H,
                _S.g_tm[i] if _S.g_tm is not None else _S.g_n[i:],
                TM=_S.g_tm is not None, G=nadd,
                BLOCK=_HELPER_ADD_BLOCK, F16=f16,
                num_warps=1 if _HELPER_ADD_BLOCK <= 256 else 4)


def raw_stats() -> list | None:
    """The engine's cumulative counters (w2e_stats layout), or None."""
    if not on():
        return None
    s = (ctypes.c_uint64 * 33)()
    _S.lib.w2e_stats(_S.eng, s)
    return list(s)


def kpi_summary() -> str:
    s = raw_stats()
    if s is None:
        return ""
    jobs, pairs, ns, mx = list(s)[:4]
    ph = "/".join(f"{v / max(jobs, 1) / 1e3:.0f}" for v in list(s)[4:8])
    n_cold, cold_ns, io_err, wait_ns = list(s)[8:12]
    cold = (f", cold reads {n_cold} experts ({cold_ns / max(n_cold, 1) / 1e3:.0f}"
            f" us each, {cold_ns / max(jobs, 1) / 1e3:.0f} us/job, compute blocked "
            f"{wait_ns / max(jobs, 1) / 1e3:.0f} us/job, read-ahead hints {s[12]} (stale {s[13]} chunks"
            f", read {s[15]}; used {s[14]} = {100 * s[14] / max(s[12], 1):.0f}% of hints, "
            f"{100 * s[14] / max(n_cold, 1):.0f}% of cold reads; used/hinted by rank "
            + " ".join(f"{s[24 + r]}/{s[16 + r]}" for r in range(8)) + "), "
            f"io errors {io_err})"
            if n_cold or io_err else "")
    return (f"; CPU experts: {pairs} pairs in {jobs} layer jobs, "
            f"{ns / max(jobs, 1) / 1e3:.0f} us/job (max {mx / 1e3:.0f}; "
            f"prep/w13/act/w2 {ph}), GPU wait {_wait_us():.0f} us/layer, "
            f"ack timeouts {int(_S.err.item())}{cold}{_pf_kpi()}{_helper_kpi()}"
            f"{_route_kpi()}")


def _pf_kpi() -> str:
    if not _PF or _PF_MODE == "slice":
        return ""
    p = (ctypes.c_uint64 * 6)()
    _S.lib.w2e_pf_stats(_S.eng, p)
    return (f", cache prefetch {p[0]} runs ({p[1] / max(p[0], 1):.1f} experts,"
            f" {p[3] / max(p[0], 1) / 1e3:.0f} us, aborted {p[2]}), job experts"
            f" prefetched {p[4]}/{p[5]} = {100 * p[4] / max(p[5], 1):.0f}%")


def _route_kpi() -> str:
    """Decode-call routes since serving began: main-pool misses, then how
    they split (helper-held / sent to the helper / CPU)."""
    if _S.rstat is None:
        return ""
    v, ms, he, hs, c, _t, of = _S.rstat.tolist()[:7]
    out = f"; routes {v}: main miss {100 * ms / max(v, 1):.1f}%"
    if _S.g_offd is not None:
        out += f" (incl. offloaded {100 * of / max(v, 1):.1f}%)"
    if _S.g_eng:
        out += (f", of misses helper-held {100 * he / max(ms, 1):.1f}% / "
                f"sent {100 * hs / max(ms, 1):.1f}%")
    return out + f", CPU {100 * c / max(ms, 1):.1f}% of misses"


def _helper_kpi() -> str:
    if not _S.g_eng:
        return ""
    ns, n = _S.g_wait.tolist()
    if not isinstance(_S.g_eng, int):       # helper process (M0)
        return (f"; helper process: wait {ns / max(n, 1) / 1e3:.0f} us/layer"
                + _busy_kpi() + _link_kpi()
                + (_S.g_pdyn.kpi() if _S.g_pdyn is not None else ""))
    s = (ctypes.c_uint64 * 33)()
    _S.lib.w2e_stats(_S.g_eng, s)
    return (f"; helper GPU: {s[0]} layer jobs, wait {ns / max(n, 1) / 1e3:.0f}"
            f" us/layer" + (_S.g_dyn.kpi() if _S.g_dyn is not None else ""))


_BUSY_LAST = {}


def _busy_kpi() -> str:
    """M3t: per helper daemon, jobs and GPU busy (launch -> ack) since the
    previous KPI line, as a share of the wall time in between."""
    import time

    from vllm.model_executor.layers.quantization.utils import moe_w2_helper
    if not (moe_w2_helper.rocm() and _S.serving):
        return ""
    out = []
    now = time.monotonic()
    for g, pr in enumerate(_S.g_engs):
        try:
            r = pr.request({"stats": 1})
        except Exception:  # noqa: BLE001 - KPI only
            return ""
        t0, j0, b0 = _BUSY_LAST.get(g, (_S.t_serve, 0, 0))
        _BUSY_LAST[g] = (now, r["jobs"], r["busy_ns"])
        dj, db = r["jobs"] - j0, r["busy_ns"] - b0
        dt = max(now - t0, 1e-3)
        out.append(f"{100 * db / 1e9 / dt:.0f}% ({dj} jobs, "
                   f"{db / max(dj, 1) / 1e3:.0f} us/job)")
    return ", busy per card since last KPI " + " / ".join(out)


def _link_kpi() -> str:
    """Per helper device, decode bytes over its link since serving began:
    x (bf16) read + y (f32) written for every token of a rung layer, plus
    ids / weights / mask; from the route counters (V620: no PCIe counter)."""
    import time
    if _S.rstat is None or not _S.t_serve:
        return ""
    tok = int(_S.rstat[5])
    nb = tok * (_S.H * 6 + _KCAP * 12)
    dt = max(time.monotonic() - _S.t_serve, 1e-3)
    return (f", link per device: decode {nb / 2**30:.1f} GiB "
            f"({nb / dt / 2**20:.0f} MiB/s avg since serving)")


_PDYN = os.getenv("VLLM_MOE_W2_HELPER_DYN", "0") == "1"
# M4 load balancing (docs/HELPER_LOADBALANCE_DESIGN.md): per helper card,
# copies of k of each layer's top-ranked experts; decode calls with
# T >= OFF_T hand every route to them to the helpers
# M7 load-based routing: "held" = no copies; at T >= OFF_T every expert a
# helper card holds is computed there, also when the main pool has it, so the
# main GPU keeps only the experts before VLLM_MOE_W2_HELPER_SKIP. Below OFF_T
# the main pool serves its hits as usual.
# "live:N" = the same, but the N most used experts of the main pool (its live
# decayed counts, all layers together) stay on the main GPU: a fixed list sent
# twice the routes a small live pool misses (M8, 12-25).
_OFF_ENV = os.getenv("VLLM_MOE_W2_HELPER_OFF", "").strip()
_OFF_LIVE = int(_OFF_ENV[5:]) if _OFF_ENV.startswith("live:") else 0
_OFF_HELD = _OFF_ENV == "held" or _OFF_LIVE > 0
_OFF = [] if _OFF_HELD else [
    int(x) for x in os.getenv("VLLM_MOE_W2_HELPER_OFF", "").split(",")
    if x.strip()]
_OFF_T = int(os.getenv("VLLM_MOE_W2_HELPER_OFF_T", "8"))


class _ProcDyn:
    """VLLM_MOE_W2_HELPER_DYN=1 (M3p): the helper daemons' rows are a
    dynamic cache of the main pool's misses, NOT exclusive (slice split: the
    main pool caches as before; a helper expert gets only the routes the main
    pool misses). Hotness = decayed count of main-pool misses (_req_kernel
    CNT). Per layer, rows are fixed per device (the start slice); a missed
    expert the helpers lack takes a free row, or evicts the coldest held one
    of its layer that it beats by MARGIN (held experts the main pool now
    holds count as cold: their routes no longer miss).

    Order (a route is never computed twice or lost): admit = daemon loads
    the row and maps it, replies, THEN the device ownership bit is set;
    evict = clear the bit, then the daemon unmaps the row once the device
    step counter shows every step that could have read the old bit is done."""

    def __init__(self, dev, keys, parts, procs):
        import threading

        import numpy as np
        from vllm.model_executor.layers.quantization.utils import (
            moe_w2_delta)
        self.np = np
        self.dev, self.keys, self.procs = dev, list(keys), procs
        n, E = _S.g_own.shape
        self.n, self.E, self.G = n, E, len(parts)
        self.where = np.full((n, E), -1, np.int32)   # device, -2 = leaving
        self.rowof = {}
        for g in range(self.G):
            for i in range(n):
                for r, e in enumerate(parts[g][i]):
                    self.where[i, int(e)] = g
                    self.rowof[(i, int(e))] = (g, r)
        self.free = {}                 # (g, i) -> free rows
        self.pending = []              # (device seq to reach, g, i, e, row)
        self.score = np.zeros((n, E))
        self.last = np.zeros((n, E), np.int64)
        self.cnt_h = torch.zeros((n, E), dtype=torch.int32, pin_memory=True)
        self.res_h = torch.zeros((n, E), dtype=torch.int32, pin_memory=True)
        self.seq_h = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.st = moe_w2_delta._TIER.slot_table
        # VLLM_MOE_W2_HELPER_DYN_SCORE=main (M3r): rank by the main pool's own
        # decayed counts (every route), so a fresh main-pool victim enters at
        # its true frequency. Worse (M3r 12-21: held 20.6% vs 28.3% of misses,
        # 2x the loads): the 5 s counts of the long tail churn. Default miss.
        self.freq = (moe_w2_delta._TIER._freq
                     if os.getenv("VLLM_MOE_W2_HELPER_DYN_SCORE", "miss")
                     == "main" else None)
        self.kcpu = torch.tensor([int(k) for k in self.keys], dtype=torch.long)
        self.kidx = torch.tensor([int(k) for k in self.keys],
                                 dtype=torch.long, device=dev)
        self.fill = int(os.getenv("VLLM_MOE_W2_HELPER_FILL", "8"))
        self.margin = float(os.getenv("VLLM_MOE_W2_HELPER_MARGIN", "1.25"))
        self.half = float(os.getenv("VLLM_MOE_W2_DELTA_DECAY_S", "30"))
        self.period = float(os.getenv("VLLM_MOE_W2_HELPER_PERIOD_MS",
                                      "50")) / 1e3
        self.loads = self.evicts = self.passes = 0
        self.d_loads = [0] * self.G
        self.d_bytes = [0] * self.G
        self.d_s = [0.0] * self.G
        self.side = torch.cuda.Stream(device=dev)
        self.th = threading.Thread(target=self._loop,
                                   name="moe_w2_procdyn", daemon=True)
        self.th.start()

    def _loop(self) -> None:
        import time
        while not _S.serving:          # no CUDA work during graph capture
            time.sleep(0.5)
        t_last = time.monotonic()
        while True:
            time.sleep(self.period)
            try:
                now = time.monotonic()
                self._pass(0.5 ** ((now - t_last) / self.half))
                t_last = now
            except Exception as e:  # noqa: BLE001 - never kill serving
                logger.warning_once("moe_w2 dynamic helper (proc) pass "
                                    "failed: %s", e)

    def _bits(self, ie, val: int) -> None:
        if not ie:
            return
        ii = torch.tensor([a for a, _b in ie], dtype=torch.long)
        ee = torch.tensor([b for _a, b in ie], dtype=torch.long)
        _S.g_own[ii, ee] = val
        with torch.cuda.device(self.dev), torch.cuda.stream(self.side):
            _S.g_snap.index_put_((ii.to(self.dev), ee.to(self.dev)),
                                 torch.tensor(val, dtype=_S.g_snap.dtype,
                                              device=self.dev))
        self.side.synchronize()

    def _pass(self, decay: float) -> None:
        np = self.np
        with torch.cuda.device(self.dev), torch.cuda.stream(self.side):
            self.cnt_h.copy_(_S.g_cnt, non_blocking=True)
            self.res_h.copy_(self.st.index_select(0, self.kidx),
                             non_blocking=True)
            self.seq_h.copy_(_S.seq, non_blocking=True)
        self.side.synchronize()
        self.passes += 1
        c = self.cnt_h.numpy().astype(np.int64)
        delta = c - self.last
        self.last = c
        if self.freq is not None:
            self.score = self.freq.index_select(0, self.kcpu).numpy().astype(
                np.float64)
            recent = self.score > 0
        else:
            self.score *= decay
            self.score += delta
            recent = delta > 0
        seq = int(self.seq_h[0])
        main = self.res_h.numpy() >= 0
        # matured evictions -> unmap on the daemon, row free
        drops = [[] for _ in range(self.G)]
        keep = []
        for need, g, i, e, r in self.pending:
            if seq >= need:
                drops[g].append([i, e])
                self.free.setdefault((g, i), []).append(r)
                self.where[i, e] = -1
            else:
                keep.append((need, g, i, e, r))
        self.pending = keep
        cand = recent & (self.where == -1) & ~main
        ci, ce = np.nonzero(cand)
        loads = [[] for _ in range(self.G)]
        evict = []
        if ci.size:
            order = np.argsort(-self.score[ci, ce], kind="stable")[:self.fill]
            eff = np.where(main, 0.0, self.score)
            for i, e in zip(ci[order].tolist(), ce[order].tolist()):
                g = next((g for g in range(self.G)
                          if self.free.get((g, i))), None)
                if g is not None:
                    r = self.free[(g, i)].pop()
                    loads[g].append([i, r, e])
                    continue
                held = np.flatnonzero(self.where[i] >= 0)
                if held.size == 0:
                    continue
                v = int(held[np.argmin(eff[i, held])])
                if self.score[i, e] > eff[i, v] * self.margin + 1.0:
                    evict.append((i, v))
                    eff[i, v] = np.inf      # not twice in one pass
        for g in range(self.G):
            if not drops[g] and not loads[g]:
                continue
            rep = self.procs[g].request({"drop": drops[g], "load": loads[g]})
            self.d_loads[g] = rep["loads"]
            self.d_bytes[g] = rep["bytes"]
            self.d_s[g] = rep["load_s"]
            for i, r, e in loads[g]:
                self.where[i, e] = g
                self.rowof[(i, e)] = (g, r)
            self.loads += len(loads[g])
            self._bits([(i, e) for i, _r, e in loads[g]], 1)
        if evict:
            self._bits(evict, 0)
            # the step that may have read the old bit has seq <= now; one
            # later step starts only after it finished (its joins waited)
            with torch.cuda.device(self.dev), torch.cuda.stream(self.side):
                self.seq_h.copy_(_S.seq, non_blocking=True)
            self.side.synchronize()
            now = int(self.seq_h[0])
            for i, e in evict:
                g, r = self.rowof.pop((i, e))
                self.where[i, e] = -2
                self.pending.append((now + 2, g, i, e, r))
                self.evicts += 1

    def kpi(self) -> str:
        nl = sum(self.d_loads)
        nb = sum(self.d_bytes)
        ts = max(self.d_s) if self.d_s else 0.0
        import time
        dt = max(time.monotonic() - _S.t_serve, 1e-3) if _S.t_serve else 1.0
        np = self.np
        sc = self.score
        hot = [float(sc[self.where == g].sum()) for g in range(self.G)]
        tot = max(sum(hot), 1e-9)
        share = "/".join(f"{100 * h / tot:.0f}" for h in hot)
        held = "/".join(str(int((self.where == g).sum())) for g in range(self.G))
        return (f", dynamic: {held} held per card (hotness {share}%), "
                f"{self.loads} loads ({nb / 2**30:.1f} GiB, "
                f"{nb / dt / 2**20:.0f} MiB/s avg, "
                f"{1e3 * ts / max(nl, 1):.1f} ms/load), "
                f"{self.evicts} evictions, {self.passes} passes")


class _DynHelper:
    """Dynamic helper cache (VLLM_MOE_W2_HELPER_SPLIT=dyn), one rule: the
    helper holds the hottest experts the main GPU does not serve. Hotness =
    decayed count of routes the main GPU missed (_req_kernel CNT: helper's
    and CPU's), same half-life as the main pool. Each pass loads the
    hottest CPU-served experts into free rows and frees the coldest held
    ones that a candidate beats by MARGIN; an expert the main pool took
    (prefill fills) leaves the helper (YIELD, default on). Exclusive with
    the main GPU.

    Ownership change order (a route is never dropped or computed twice):
    admit = load row, sync, map it on the helper, THEN set g_own (host);
    evict = clear g_own, then free the row once the step counter shows
    every step that could have snapshotted the old bit has finished."""

    def __init__(self, btier, keys, hlp, fb):
        import threading

        import numpy as np
        self.np = np
        self.bt, self.keys, self.h = btier, list(keys), hlp
        n, E = _S.g_own.shape
        self.n, self.E = n, E
        self.own = _S.g_own.numpy()
        self.never = np.zeros((n, E), bool)
        self.never[np.arange(n), np.asarray(fb)] = True
        self.score = np.zeros((n, E))
        self.cnt_h = torch.zeros((n, E), dtype=torch.int32, pin_memory=True)
        self.last = np.zeros((n, E), np.int64)
        self.pending = []           # (seq to wait for, layer idx, expert)
        self.busy = np.zeros((n, E), bool)
        self.fill = int(os.getenv("VLLM_MOE_W2_HELPER_FILL", "16"))
        self.margin = float(os.getenv("VLLM_MOE_W2_HELPER_MARGIN", "1.25"))
        self.half = float(os.getenv("VLLM_MOE_W2_DELTA_DECAY_S", "30"))
        self.yield_ = os.getenv("VLLM_MOE_W2_HELPER_YIELD", "1") == "1"
        self.period = float(os.getenv("VLLM_MOE_W2_HELPER_PERIOD_MS", "10")) / 1e3
        self.loads = self.evicts = self.yields = self.cold_skips = 0
        self.side = torch.cuda.Stream(device=btier.dev)
        self.ev = torch.cuda.Event()
        rm = getattr(btier._store, "_rowmaps", None)
        # all experts pinned (no RAM_GB): no row maps; tensor parallel: -1 =
        # another rank's expert (never a candidate here)
        self.rowmaps = [rm.get(k) if rm else None for k in self.keys]
        self.th = threading.Thread(target=self._loop, name="moe_w2_dynhelper",
                                   daemon=True)
        self.th.start()

    def _seq(self) -> int:
        return int(_S.glob[0]) >> 7

    def _loop(self) -> None:
        import time
        # no CUDA calls from this thread until vLLM's graph capture is over
        # (global-mode capture fails on another thread's stream work): wait
        # until the worker finished capture (gpu_worker.compile_or_warm_up_model)
        while not _S.serving:
            time.sleep(0.5)
        t_last = time.monotonic()
        while True:
            time.sleep(self.period)
            try:
                now = time.monotonic()
                self._pass(0.5 ** ((now - t_last) / self.half))
                t_last = now
            except Exception as e:  # noqa: BLE001 - never kill serving
                logger.warning_once("moe_w2 dynamic helper pass failed: %s", e)

    def _pass(self, decay: float) -> None:
        np = self.np
        with torch.cuda.device(self.bt.dev), torch.cuda.stream(self.side):
            self.cnt_h.copy_(_S.g_cnt, non_blocking=True)
            self.ev.record(self.side)
        self.ev.synchronize()
        c = self.cnt_h.numpy().astype(np.int64)
        delta = c - self.last
        self.last = c
        self.score *= decay
        self.score += delta
        seq = self._seq()
        # rows of evicted experts: free once no running step can route there
        keep = []
        for need, i, e in self.pending:
            if seq >= need:
                self.h.free_rows.append(self.h.unpublish(i, e))
                self.busy[i, e] = False
            else:
                keep.append((need, i, e))
        self.pending = keep
        mirror = self.bt._mirror
        held = self.own != 0
        # the main pool took it (prefill fills): main wins, the helper lets
        # go. RH5: 25.8 tok/s against 25.3 with YIELD=0 (3.7x fewer loads,
        # but the helper then computes routes main holds: wait 16 -> 60 us)
        for i, k in (enumerate(self.keys) if self.yield_ else ()):
            row = held[i]
            if row.any():
                both = np.flatnonzero(row & (mirror[k].numpy() >= 0))
                for e in both:
                    self._evict(i, int(e))
                    self.yields += 1
        if not delta.any():
            return
        held = self.own != 0
        cand = (delta > 0) & ~held & ~self.never & ~self.busy
        for i, k in enumerate(self.keys):
            if cand[i].any():
                cand[i] &= mirror[k].numpy() < 0
        ci, ce = np.nonzero(cand)
        if ci.size == 0:
            return
        order = np.argsort(-self.score[ci, ce], kind="stable")[:self.fill]
        ci, ce = ci[order], ce[order]
        # evict the coldest held experts the candidates beat
        hs = np.where(held & ~self.busy, self.score, np.inf)
        # rows already on their way back count as free
        need = max(0, len(ci) - len(self.h.free_rows) - len(self.pending))
        if need:
            flat = np.argpartition(hs.ravel(), min(need, hs.size - 1))[:need]
            vic = sorted(flat, key=lambda f: hs.ravel()[f])
            best = sorted(self.score[ci, ce], reverse=True)
            for f, sc in zip(vic, best):
                vs = hs.ravel()[f]
                if not np.isfinite(vs) or sc <= vs * self.margin + 1.0:
                    break
                self._evict(*map(int, np.unravel_index(f, hs.shape)))
        # admit into free rows
        adm = []
        for i, e in zip(ci.tolist(), ce.tolist()):
            if not self.h.free_rows:
                break
            rmap = self.rowmaps[i]
            if rmap is not None and rmap[e] < 0:
                self.cold_skips += 1      # not pinned: stays a CPU expert
                continue
            adm.append((i, e, self.h.free_rows.pop()))
        if not adm:
            return
        with self.bt._lock:
            rows = self.bt._store.rows_for(
                [(self.keys[i], e) for i, e, _r in adm])
            for (i, e, r), src in zip(adm, rows):
                self.h.load_row(r, src)
            self.h.sync_loads()
        for i, e, r in adm:
            self.h.publish(i, e, r)
            self.own[i, e] = 1
            self.loads += 1

    def _evict(self, i: int, e: int) -> None:
        self.own[i, e] = 0
        self.busy[i, e] = True
        self.evicts += 1
        # steps up to the current one may hold the old bit; seq + 2 starts
        # only after seq + 1 started, i.e. after seq finished (its joins
        # waited for every helper job of that step)
        self.pending.append((self._seq() + 2, i, e))

    def kpi(self) -> str:
        return (f", dynamic: {len(self.h.row_of)} held, {self.loads} loads, "
                f"{self.evicts} evictions ({self.yields} to the main GPU)"
                + (f", {self.cold_skips} cold skips" if self.cold_skips else ""))


def _wait_us() -> float:
    ns, n = _S.wait.tolist()
    return ns / max(n, 1) / 1e3
