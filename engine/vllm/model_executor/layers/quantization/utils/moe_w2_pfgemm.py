# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grouped prefill GEMM for the FP4 tier (moe_w4 planes), large chunks.

The w4 tier's mma kernel (moe_w2_mma, tier "w4") is a decode kernel: prefill
feeds it M<=4 sub-entries, so every expert's weights are read and decoded
once per 4 tokens. At a 2k-16k token chunk that runs at ~23 TFLOP/s on H200
(PP1206 storm profile: 66% of a 31k prefill). This kernel computes one
(expert, token tile) per program instead:

  * tokens: the prefill path's 16-row expert blocks (moe_align layout,
    expert_blocks / num_post), consecutive blocks of one expert merged into
    a BM-row tile; the tile table is derived on the device (no host sync)
  * weights: the FP4 pool slot of the expert (fragment-major e2m1 plane +
    UE8M0 scale plane, pack_fp4_fragment_major / pack_scales), decoded to
    bf16 in registers by a short PTX sequence: the e2m1 bits are placed
    under the bf16 exponent (exact, zero stays zero) and one bf16x2 FMA
    applies 2^(scale-1) (folds the 2^126 placement bias)
  * activations: the row-major e4m3 rows + per-32 f32 scales of the
    existing path, expanded to bf16 in the tile; bf16 x bf16 -> f32 tl.dot
    (wgmma on SM90)

Deterministic (no atomics, fixed K order). Results differ from the mma
kernel by bf16 rounding of the scaled activation and summation order
(PFK1206 bench: 3e-3 worst relative vs an fp32 reference, same as moe_w4).

PFK1206 H200 (one layer, TP2 shapes, routed experts): 2k tokens 18.8 ->
5.9 ms, 16k tokens 144.7 -> 19.6 ms.
"""

import os

import torch
import triton
import triton.language as tl

ENABLED = os.getenv("VLLM_MOE_W2_PF_GROUPED", "1") == "1"
# smallest prefill chunk (tokens) that takes this path
MIN_T = int(os.getenv("VLLM_MOE_W2_PF_GROUPED_MIN", "256"))

_DEC_ASM = tl.constexpr("""{
 .reg .b32 v, t, u, l, h, z;
 mov.b32 z, 0x80008000;
 prmt.b32 v, $4, $4, 0x1100;
 shl.b32 t, v, 6; and.b32 t, t, 0x01C001C0; shl.b32 u, v, 12; and.b32 u, u, 0x80008000; or.b32 l, t, u;
 shl.b32 t, v, 2; and.b32 t, t, 0x01C001C0; shl.b32 u, v, 8; and.b32 u, u, 0x80008000; or.b32 h, t, u;
 fma.rn.bf16x2 $0, l, $5, z; fma.rn.bf16x2 $2, h, $5, z;
 prmt.b32 v, $4, $4, 0x3322;
 shl.b32 t, v, 6; and.b32 t, t, 0x01C001C0; shl.b32 u, v, 12; and.b32 u, u, 0x80008000; or.b32 l, t, u;
 shl.b32 t, v, 2; and.b32 t, t, 0x01C001C0; shl.b32 u, v, 8; and.b32 u, u, 0x80008000; or.b32 h, t, u;
 fma.rn.bf16x2 $1, l, $6, z; fma.rn.bf16x2 $3, h, $6, z;
}""")


def supported() -> bool:
    return ENABLED and torch.cuda.get_device_capability() >= (8, 0)


@triton.jit
def _w4g_kernel(A, AS, C, EIDS, NPOST, FSLOT, START, fpool, slot_bytes,
                off_w, off_s, n_experts, n_rows, mblock,
                K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                KBS: tl.constexpr, SWAP: tl.constexpr, BMB: tl.constexpr):
    BK: tl.constexpr = KBS * 64
    G: tl.constexpr = K // 32
    pid_n = tl.program_id(0)
    p = tl.program_id(1)
    if tl.load(START + p) == 0:
        return
    npb = tl.load(NPOST) // mblock
    e = tl.load(EIDS + p)
    e = tl.minimum(tl.maximum(e, 0), n_experts - 1)
    fslot = tl.load(FSLOT + e).to(tl.int64)
    if fslot < 0:
        return                      # not FP4-resident: masked by miss_rows
    # blocks of this tile: p .. p+BMB-1 while same expert and live
    bi = tl.arange(0, BMB)
    pe = tl.load(EIDS + p + bi, mask=(p + bi) < npb, other=-1)
    same = (pe == tl.load(EIDS + p)) & ((p + bi) < npb)
    nblk = tl.sum(tl.cumprod(same.to(tl.int32), 0))
    m = nblk * mblock
    r0 = p.to(tl.int64) * mblock
    sb = fpool.to(tl.pointer_type(tl.uint8)) + fslot * slot_bytes
    W = sb + off_w
    S = sb + off_s

    n = pid_n * BN + tl.arange(0, BN)
    nb = n // 16
    r16 = n % 16
    row_byte = (r16 % 8) * 64 + (r16 // 8) * 8
    # byte column c = (kbi, k32, t, half, jh): 4 consecutive c share a group
    c = tl.arange(0, BK // 2)
    c_off = ((c // 32) * 512 + ((c // 4) % 4) * 16 + ((c // 16) % 2) * 4
             + c % 4)
    # tile column q = 2c + nibble -> k within the step
    q = tl.arange(0, BK)
    qc = q // 2
    qk = ((qc // 32) * 64 + ((qc // 16) % 2) * 32 + ((qc // 2) % 2) * 16
          + ((qc // 4) % 4) * 4 + (qc % 2) * 2 + q % 2)
    gq = tl.arange(0, BK // 32)

    offs_m = tl.arange(0, BM)
    mask_m = offs_m < m
    rows = r0 + offs_m
    acc = tl.zeros((BN, BM) if SWAP else (BM, BN), dtype=tl.float32)
    for kb0 in range(0, K // 64, KBS):
        wb = tl.load(W + (nb * (K // 64) + kb0)[:, None] * 512
                     + row_byte[:, None] + c_off[None, :])
        sc = tl.load(S + (nb[:, None] * G + kb0 * 2 + gq[None, :]) * 16
                     + r16[:, None]).to(tl.int32)            # [BN, BK/32]
        s2 = tl.reshape(tl.broadcast_to(
            ((sc + 126) << 7).to(tl.int16).to(tl.bfloat16, bitcast=True)
            [:, :, None], (BN, BK // 32, 16)), (BN, BK // 2))
        wlo, whi = tl.inline_asm_elementwise(
            _DEC_ASM, "=r,=r,=r,=r,r,r,r", [wb, s2],
            dtype=(tl.bfloat16, tl.bfloat16), is_pure=True, pack=4)
        w = tl.reshape(tl.join(wlo, whi), (BN, BK))
        a8 = tl.load((A + rows[:, None] * K + kb0 * 64 + qk[None, :]).to(
            tl.pointer_type(tl.float8e4nv)), mask=mask_m[:, None], other=0.0)
        asc = tl.load(AS + rows[:, None] * G + kb0 * 2 + gq[None, :],
                      mask=mask_m[:, None], other=0.0)       # [BM, BK/32]
        asb = tl.reshape(tl.broadcast_to(asc[:, :, None], (BM, BK // 32, 32)),
                         (BM, BK))
        a = (a8.to(tl.float32) * asb).to(tl.bfloat16)
        if SWAP:
            acc = tl.dot(w, tl.trans(a), acc)
        else:
            acc = tl.dot(a, tl.trans(w), acc)
    if SWAP:
        tl.store(C + rows[None, :] * n_rows + n[:, None], acc.to(tl.bfloat16),
                 mask=mask_m[None, :])
    else:
        tl.store(C + rows[:, None] * n_rows + n[None, :], acc.to(tl.bfloat16),
                 mask=mask_m[:, None])


# (BM, BN, KBS, SWAP, warps, stages); H200 PFK1206 picks
_SMALL = (32, 128, 1, 1, 4, 2)       # <= ~64 rows per expert (2k chunks)
_LARGE = (128, 128, 2, 0, 4, 2)


def _cfg(avg_rows: float, K: int):
    cfg = _SMALL if avg_rows < 96 else _LARGE
    if (K // 64) % cfg[2]:
        cfg = (cfg[0], cfg[1], 1) + cfg[3:]
    return cfg


def tile_starts(expert_blocks: torch.Tensor, BMB: int) -> torch.Tensor:
    """u8 [nblk]: 1 where a BM-row tile starts (first block of an expert
    run, then every BMB blocks). Device ops only. Dead blocks past num_post
    are rejected in the kernel."""
    e = expert_blocks
    nblk = e.numel()
    idx = torch.arange(nblk, device=e.device, dtype=torch.int32)
    first = torch.ones(nblk, dtype=torch.bool, device=e.device)
    if nblk > 1:
        first[1:] = e[1:] != e[:-1]
    run0 = torch.cummax(torch.where(first, idx, torch.zeros_like(idx)),
                        0).values
    return ((idx - run0) % BMB == 0).to(torch.uint8)


def gemm(a_rm, as_, c, expert_blocks, num_post, fslot_row, fpool,
         slot_bytes, off_w, off_s, n_experts, K, n_rows, mblock, avg_rows,
         stream=None):
    """c[rows, n_rows] = (a_rm * as_) @ W[e]^T for every live 16-row block
    whose expert is FP4-resident. a_rm: e4m3 rows (u8/fp8 view) [slots, K];
    as_: f32 [slots, K/32]; c: bf16 [slots, n_rows]."""
    BM, BN, KBS, SWAP, nw, ns = _cfg(avg_rows, K)
    if BM % mblock or n_rows % BN or K % 64:
        raise ValueError(f"moe_w2_pfgemm: unsupported shape K={K} N={n_rows} "
                         f"mblock={mblock}")
    BMB = BM // mblock
    nblk = expert_blocks.numel()
    grid = (n_rows // BN, nblk)

    def _go():
        start = tile_starts(expert_blocks, BMB)
        _w4g_kernel[grid](
            a_rm, as_, c, expert_blocks, num_post, fslot_row, start,
            fpool, slot_bytes, off_w, off_s, n_experts, n_rows, mblock,
            K=K, BM=BM, BN=BN, KBS=KBS, SWAP=SWAP, BMB=BMB,
            num_warps=nw, num_stages=ns)

    cur = torch.cuda.current_stream()
    if stream is not None and not isinstance(stream, int):
        stream = stream.value or 0
    if stream is None or stream == cur.cuda_stream:
        _go()
    else:
        with torch.cuda.stream(torch.cuda.ExternalStream(stream)):
            _go()
