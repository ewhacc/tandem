# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton port of DeepGEMM's ``fp8_mqa_logits`` (prefill, unpaged) for pre-SM90.

DeepGEMM has no pre-SM90 kernel, so on SM86/SM89 the prefill lightning
indexer ran the torch reference in ``vllm/utils/deep_gemm.py``: fp32 copies of
q and k, then per head a [rows, N] matmul + relu + scale + add over the FULL
key range (causal halves included). It is slow (a 240k prompt on one A6000
spent most of its ~22 min there, RC1203) and its temporaries (fp32 q / k plus
three 64 MiB row blocks) are not seen by the memory profiler, which only
reserves the [M, N] logits (VLLM_SPARSE_INDEXER_MAX_LOGITS_MB): issue #1
failure 3 (131k prefill OOM on a 48 GB card).

    logits[m, n] = sum_h w[m, h] * relu(q[m, h, :] . k[n, :] * k_scale[n])
                   for ks[m] <= n < ke[m], -inf elsewhere

The kernel writes the logits directly (no temporaries), skips [BM, BN] tiles
outside every row's [ks, ke) (the causal half), and decodes FP8-E4M3 to fp16
exactly with two shifts (x / 256: the 2^8 of both operands folds into the
per-column scale, relu commutes with a positive scale). fp16 holds every e4m3
value, so the products are exact and only the f32 summation order differs from
the reference.

Enabled only after ``dsv4_mqa_logits_self_test`` (attention-layer init, before
any capture) matched the torch reference on this silicon; otherwise the torch
reference stays in use. ``VLLM_DSV4_MQA_LOGITS_FORCE_TORCH=1`` disables it.
"""

import functools
import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

logger = init_logger(__name__)

_KERNEL_TRUSTED = False
_LOGGED = False


def _force_torch() -> bool:
    return os.getenv("VLLM_DSV4_MQA_LOGITS_FORCE_TORCH", "0") in (
        "1", "true", "yes", "on")


@functools.cache
def _module_build_id() -> str:
    import hashlib
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


@triton.jit
def _e4m3_to_f16_div256(b):
    """FP8-E4M3 bytes (uint16 lanes) -> fp16 value / 256, exact (normals and
    subnormals: e4m3 exponent field e, mantissa m -> fp16 fields e, m << 7,
    i.e. 2^(e-15) instead of 2^(e-7))."""
    u = ((b & 0x80) << 8) | ((b & 0x7F) << 7)
    return u.to(tl.float16, bitcast=True)


@triton.jit
def _mqa_logits_kernel(
    q_ptr,          # uint8 view of FP8 q [M, H, D]
    k_ptr,          # uint8 view of FP8 k [N, D]
    ks_ptr,         # f32 k scale [N]
    w_ptr,          # f32 [M, H]
    lo_ptr,         # int32 [M] (inclusive)
    hi_ptr,         # int32 [M] (exclusive)
    out_ptr,        # f32 [M, N]
    M,
    N,
    H,
    stride_qm,
    stride_qh,
    stride_kn,
    stride_wm,
    stride_om,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)
    m_ok = m < M
    n_ok = n < N
    lo = tl.load(lo_ptr + m, mask=m_ok, other=2147483647)
    hi = tl.load(hi_ptr + m, mask=m_ok, other=0)
    n0 = pid_n * BN
    live = (tl.min(lo, axis=0) < n0 + BN) & (tl.max(hi, axis=0) > n0)
    m64 = m.to(tl.int64)
    o_ptrs = out_ptr + m64[:, None] * stride_om + n[None, :]
    o_mask = m_ok[:, None] & n_ok[None, :]
    if live:
        d = tl.arange(0, D)
        kb = tl.load(k_ptr + n.to(tl.int64)[:, None] * stride_kn + d[None, :],
                     mask=n_ok[:, None], other=0).to(tl.uint16)
        kt = tl.trans(_e4m3_to_f16_div256(kb))                # [D, BN]
        acc = tl.zeros([BM, BN], tl.float32)
        q_row = q_ptr + m64[:, None] * stride_qm + d[None, :]
        for h in range(0, H):
            qb = tl.load(q_row + h * stride_qh, mask=m_ok[:, None],
                         other=0).to(tl.uint16)
            s = tl.dot(_e4m3_to_f16_div256(qb), kt)           # [BM, BN] f32
            w = tl.load(w_ptr + m64 * stride_wm + h, mask=m_ok, other=0.0)
            acc += tl.maximum(s, 0.0) * w[:, None]
        sc = tl.load(ks_ptr + n, mask=n_ok, other=0.0) * 65536.0
        acc = acc * sc[None, :]
        ok = (n[None, :] >= lo[:, None]) & (n[None, :] < hi[:, None])
        tl.store(o_ptrs, tl.where(ok, acc, float("-inf")), mask=o_mask)
    else:
        tl.store(o_ptrs, tl.full([BM, BN], float("-inf"), tl.float32),
                 mask=o_mask)


def mqa_logits_dsv4_triton(q_values: torch.Tensor, k_values: torch.Tensor,
                           k_scale: torch.Tensor, weights: torch.Tensor,
                           cu_seqlen_ks: torch.Tensor,
                           cu_seqlen_ke: torch.Tensor) -> torch.Tensor:
    """q_values FP8-E4M3 [M, H, D] (q scale folded into weights), k_values
    FP8-E4M3 [N, D], k_scale f32 [N], weights f32 [M, H], ks/ke int32 [M].
    Returns f32 [M, N]."""
    assert q_values.dtype == torch.float8_e4m3fn, q_values.dtype
    assert k_values.dtype == torch.float8_e4m3fn, k_values.dtype
    M, H, D = q_values.shape
    N = k_values.shape[0]
    out = torch.empty((M, N), dtype=torch.float32, device=q_values.device)
    if M == 0 or N == 0:
        return out
    q = q_values.view(torch.uint8)
    if q.stride(2) != 1:
        q = q.contiguous()
    k = k_values.view(torch.uint8)
    if k.stride(1) != 1:
        k = k.contiguous()
    ks = k_scale.reshape(N).float().contiguous()
    w = weights.float()
    if w.stride(1) != 1:
        w = w.contiguous()
    lo = cu_seqlen_ks.to(torch.int32).contiguous()
    hi = cu_seqlen_ke.to(torch.int32).contiguous()
    global _LOGGED
    if not _LOGGED:
        _LOGGED = True
        logger.info("DSv4 MQA-logits (prefill) Triton port: q%s k%s weights%s "
                    "(module build %s)", tuple(q_values.shape),
                    tuple(k_values.shape), tuple(weights.shape),
                    _module_build_id())
    BM, BN = 128, 64          # A6000 sweep: within 7% of the best tile on all shapes
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _mqa_logits_kernel[grid](
        q, k, ks, w, lo, hi, out, M, N, H,
        q.stride(0), q.stride(1), k.stride(0), w.stride(0), out.stride(0),
        D=D, BM=BM, BN=BN, num_warps=4, num_stages=2)
    return out


def _worst_row_rel(got: torch.Tensor, want: torch.Tensor) -> float:
    fin = torch.isfinite(want)
    if not bool(fin.any()):
        return 0.0
    row_ref = torch.where(fin, want.abs(), torch.zeros_like(want)) \
        .amax(dim=-1, keepdim=True).clamp_min(1.0)
    err = torch.where(fin, (got - want).abs() / row_ref,
                      torch.zeros_like(want))
    if bool((torch.isfinite(got) != fin).any()):
        return 1.0e30
    return float(err.max().item())


def _self_test_case(device: torch.device) -> float:
    """Two requests in one chunk (disjoint key ranges, the second causal),
    sizes not multiples of the tiles, a row with an empty range, real
    per-row k scales; reference = the torch fallback. Explicit f32 dtypes:
    the model loader leaves bf16 as the default dtype at init."""
    from vllm.utils.deep_gemm import _torch_fp8_mqa_logits
    g = torch.Generator(device=device).manual_seed(0)
    H, D = 64, 128
    n1, n2, m1, m2 = 157, 301, 37, 90
    N, M = n1 + n2, m1 + m2
    f32 = torch.float32
    kr = torch.randn(N, D, device=device, generator=g, dtype=f32) * \
        torch.rand(N, 1, device=device, generator=g, dtype=f32).mul(4).add(0.1)
    k_scale = kr.abs().amax(1).clamp_min(1e-4) / 448.0
    k = (kr / k_scale[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    q = (torch.randn(M, H, D, device=device, generator=g, dtype=f32) * 3).clamp(
        -448, 448).to(torch.float8_e4m3fn)
    w = torch.randn(M, H, device=device, generator=g, dtype=f32)
    ks = torch.cat([torch.zeros(m1, dtype=torch.int32, device=device),
                    torch.full((m2,), n1, dtype=torch.int32, device=device)])
    ke = torch.cat([
        torch.full((m1,), n1, dtype=torch.int32, device=device),
        n1 + torch.arange(n2 - m2 + 1, n2 + 1, dtype=torch.int32,
                          device=device)])
    ke[5] = ks[5]                                   # empty row
    got = mqa_logits_dsv4_triton(q, k, k_scale, w, ks, ke)
    want = _torch_fp8_mqa_logits((q, None), (k, k_scale), w, ks, ke)
    return _worst_row_rel(got, want)


@functools.cache
def dsv4_mqa_logits_self_test() -> None:
    """One-shot on-device check; enables the kernel iff it matches the torch
    reference on this silicon (degrades speed, never correctness)."""
    global _KERNEL_TRUSTED
    if _force_torch():
        logger.warning_once("DSv4 MQA-logits (prefill): "
                            "VLLM_DSV4_MQA_LOGITS_FORCE_TORCH=1, torch "
                            "reference in use")
        return
    if not (HAS_TRITON and torch.cuda.is_available()):
        return
    device = torch.device("cuda", torch.cuda.current_device())
    cap = torch.cuda.get_device_capability(device)
    try:
        worst = _self_test_case(device)
    except Exception as exc:                                  # pragma: no cover
        logger.error("DSv4 MQA-logits (prefill) Triton port self-test raised "
                     "%s: %s - torch reference in use", type(exc).__name__,
                     exc)
        return
    if worst <= 1e-3:
        _KERNEL_TRUSTED = True
        logger.info("DSv4 MQA-logits (prefill) Triton port self-test on "
                    "sm_%d%d: worst_row_rel=%.3e - kernel ENABLED (module "
                    "build %s)", cap[0], cap[1], worst, _module_build_id())
    else:
        logger.error("DSv4 MQA-logits (prefill) Triton port self-test FAILED "
                     "on sm_%d%d: worst_row_rel=%.3e (threshold 1e-3) - torch "
                     "reference in use (module build %s)", cap[0], cap[1],
                     worst, _module_build_id())


def maybe_mqa_logits_dsv4(q_values, k_values, k_scale, weights, cu_seqlen_ks,
                          cu_seqlen_ke) -> torch.Tensor | None:
    """Kernel logits iff the self-test trusted the kernel, else None."""
    if not (_KERNEL_TRUSTED and HAS_TRITON and not _force_torch()):
        return None
    if q_values.dtype != torch.float8_e4m3fn or \
            k_values.dtype != torch.float8_e4m3fn or q_values.shape[2] != 128:
        return None
    return mqa_logits_dsv4_triton(q_values, k_values, k_scale, weights,
                                  cu_seqlen_ks, cu_seqlen_ke)
