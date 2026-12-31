# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""WO-A as a W8A16 grouped GEMM where DeepGEMM's MXFP8 BMM is unavailable.

The MXFP8 emulation kernel dequantizes WO-A to bf16 at load and runs a cuBLAS
batched GEMV: 2 bytes per weight read every decode step (PF1, 2x RTX PRO 6000
TP2: 23.6 us per layer). Here the e4m3 weight and its per-32 E8M0 scales stay
in VRAM and small batches dequantize inside the kernel. e4m3 x 2^e8m0 is exact
in bf16, so the math equals the emulation path (bf16 x bf16, fp32 accumulate)
up to the summation order; activations stay bf16. Decode batches up to
MAX_GEMV_TOKENS use the kernel (one program tile of 16, 32, 64 or 128 tokens);
larger (prefill) calls dequantize the weight once per call and use torch.bmm,
which costs ~390 us per layer whatever the batch (M5c: 15 of 38 ms per step at
32 streams while the limit was 16).
"""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

MAX_GEMV_TOKENS = 128


@triton.jit
def _w8a16_grouped_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    z_ptr,
    M,
    R,
    K,
    sxm,
    sxg,
    swr,
    ssr,
    szm,
    szg,
    HW_FP8: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    g = tl.program_id(1)
    r = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    m = tl.arange(0, BLOCK_M)
    wrow = g * R + r
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        xt = tl.load(
            x_ptr + m[:, None] * sxm + g * sxg + k[None, :],
            mask=m[:, None] < M,
            other=0.0,
        )
        b = tl.load(w_ptr + wrow[:, None] * swr + k[None, :])
        sc = tl.load(
            s_ptr
            + wrow[:, None] * ssr
            + (k0 // 32)
            + tl.arange(0, BLOCK_K // 32)[None, :]
        ).to(tl.int32)
        if HW_FP8:
            wq = b.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            scale = tl.exp2((sc - 127).to(tl.float32))
        else:
            # e4m3 bits into fp16 position (value x 2^-8, exact incl.
            # subnormals): no FP8 conversion below SM89
            bi = b.to(tl.int32)
            h = (((bi & 0x80) << 8) | ((bi & 0x7F) << 7)).to(tl.int16)
            wq = h.to(tl.float16, bitcast=True).to(tl.float32)
            scale = tl.exp2((sc - 119).to(tl.float32))
        wd = tl.reshape(wq, (BLOCK_N, BLOCK_K // 32, 32)) * scale[:, :, None]
        wd = tl.reshape(wd.to(tl.bfloat16), (BLOCK_N, BLOCK_K))
        acc = tl.dot(xt.to(tl.bfloat16), tl.trans(wd), acc)
    tl.store(
        z_ptr + m[:, None] * szm + g * szg + r[None, :],
        acc.to(z_ptr.dtype.element_ty),
        mask=m[:, None] < M,
    )


def _dequant_bf16(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    n, k = weight.shape
    w = weight.view(torch.float8_e4m3fn).to(torch.float32).view(n, k // 32, 32)
    d = torch.exp2(scale[:, : k // 32].to(torch.float32) - 127.0)
    return (w * d.unsqueeze(-1)).view(n, k).to(torch.bfloat16)


def w8a16_wo_a(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    n_groups: int,
    o_lora_rank: int,
) -> torch.Tensor:
    """z[t, g, :] = x[t, g, :] @ W_g^T for x [T, G, D] bf16, W [G*R, D] e4m3."""
    T, G, D = x.shape
    assert G == n_groups and weight.shape == (G * o_lora_rank, D)
    z = torch.empty((T, G, o_lora_rank), dtype=x.dtype, device=x.device)
    if T == 0:
        return z
    if T > MAX_GEMV_TOKENS:
        w = _dequant_bf16(weight, scale).view(G, o_lora_rank, D)
        torch.bmm(x.transpose(0, 1), w.transpose(1, 2), out=z.transpose(0, 1))
        return z
    x = x if x.stride(-1) == 1 else x.contiguous()
    block_n = 32
    assert o_lora_rank % block_n == 0 and D % 256 == 0
    _w8a16_grouped_gemv_kernel[(o_lora_rank // block_n, G)](
        x,
        weight.view(torch.uint8),
        scale,
        z,
        T,
        o_lora_rank,
        D,
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        scale.stride(0),
        z.stride(0),
        z.stride(1),
        HW_FP8=current_platform.has_device_capability(89),
        BLOCK_M=max(16, triton.next_power_of_2(T)),
        BLOCK_N=block_n,
        BLOCK_K=128 if T > 64 else 256,
        num_warps=8 if T > 64 else 4,
        num_stages=2 if T > 64 else 3,
    )
    return z
