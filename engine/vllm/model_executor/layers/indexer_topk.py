# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-k kernels for the DSA sparse attention indexer."""

import functools
import os

import torch

from vllm import _custom_ops as ops
from vllm.config import get_current_vllm_config
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer
from vllm.v1.worker.workspace import current_workspace_manager

RADIX_TOPK_WORKSPACE_SIZE = 1024 * 1024

# cooperative_topk's hard row limit: one cluster wave covers at most this many
# rows. "auto" uses cooperative_topk for every batch within the limit and falls
# back to persistent_topk past it; explicit ``cooperative`` requests are
# validated against the same bound.
AUTO_COOPERATIVE_MAX_ROWS = 64

# moe_w2 (VLLM_MOE_W2_STABLE_TOPK=1): the radix top-k kernels emit the selected
# indices in atomicAdd order, so two runs of the same step attend in a
# different summation order once a row has more than topk candidates; the
# 2-bit MoE amplifies that into different logits, which breaks the exact
# replay contract of the base-cache miss replay and the confidence gate.
# Sorting the selection (ascending index, -1 fill last) fixes the order.
_STABLE_TOPK = os.getenv("VLLM_MOE_W2_STABLE_TOPK", "0") == "1"


def _sort_topk_inplace(topk_indices: torch.Tensor) -> None:
    big = torch.iinfo(topk_indices.dtype).max
    keyed = torch.where(topk_indices < 0, big, topk_indices)
    srt = keyed.sort(dim=-1).values
    topk_indices.copy_(torch.where(srt == big, IDX_OOB_FILL_VALUE, srt))

# moe_w2 diagnostic (VLLM_MOE_W2_TOPK_TIESTAT=1, TK1204): the radix top-k
# kernels place keys that tie at the k-th value with atomics, so the SELECTED
# SET (not only the order) changes run to run. The indexer logit is a sum of
# weighted ReLU terms, so a row with fewer than k positive candidates puts its
# cutoff inside a block of exact zeros. Counts per path (0 prefill, 1 decode):
# rows, rows longer than k, rows whose cutoff falls in tied zeros. GPU-side,
# graph-safe; the runner logs it (tie_stat_report).
_TIESTAT = os.getenv("VLLM_MOE_W2_TOPK_TIESTAT", "0") == "1"
_TIE_COUNTS: torch.Tensor | None = None


def tie_stat(logits: torch.Tensor, row_start: torch.Tensor,
             row_end: torch.Tensor, k: int, path: int) -> None:
    global _TIE_COUNTS
    if _TIE_COUNTS is None:
        if torch.cuda.is_current_stream_capturing():
            return
        _TIE_COUNTS = torch.zeros(2, 3, dtype=torch.int64, device=logits.device)
    cols = torch.arange(logits.shape[1], device=logits.device)
    valid = (cols.unsqueeze(0) >= row_start.unsqueeze(1)) & (
        cols.unsqueeze(0) < row_end.unsqueeze(1))
    n_len = valid.sum(1)
    n_pos = (valid & (logits > 0)).sum(1)
    n_zero = (valid & (logits == 0)).sum(1)
    long_ = n_len > k
    tied = long_ & (n_pos < k) & (n_pos + n_zero > k)
    upd = torch.stack([torch.ones_like(n_len).sum(), long_.sum(), tied.sum()])
    _TIE_COUNTS[path].add_(upd)


# VLLM_MOE_W2_TOPK_TIEFIX=1 (prefill; eager, so a data-dependent row subset
# is fine): after the CUDA top-k, rows whose k-th value is tied (more valid
# elements equal it than were selected: ReLU zeros, or equal positive scores
# of repeated text) are
# recomputed with a stable sort (ties to the lowest column), so the
# selected SET is the same on every run (TK1205: a value perturbation alone
# does not survive the 16-bit histogram path of rows <= 8192). With
# VLLM_MOE_W2_STABLE_TOPK the prefill rows are also sorted (fixed order).
_TIEFIX = os.getenv("VLLM_MOE_W2_TOPK_TIEFIX", "0") == "1"


# Row chunk bound for the tie check: the masks below are rows x columns, so
# a whole 16k-row prefill chunk at long context took several GiB of temporaries
# and ran out of memory at boot when the FP4 pool filled the GPU (PB1209:
# BASE_GB=73 TP2, 768 MiB short in the warmup). Chunking keeps the result the
# same (rows are independent) with ~64M elements per mask.
_TIEFIX_CHUNK_ELEMS = int(os.getenv("VLLM_MOE_W2_TOPK_TIEFIX_CHUNK", str(1 << 26)))


def _tie_fix_rows(logits: torch.Tensor, row_start: torch.Tensor,
                  row_end: torch.Tensor, out: torch.Tensor, k: int) -> None:
    n = out.shape[0]
    cols = torch.arange(logits.shape[1], device=logits.device)
    valid = (cols.unsqueeze(0) >= row_start[:n].unsqueeze(1)) & (
        cols.unsqueeze(0) < row_end[:n].unsqueeze(1))
    lg = logits[:n]
    # k-th value = the smallest selected score (the kernel's own output);
    # a row is ambiguous when more valid elements equal it than were taken,
    # whatever the value (exact zeros of the ReLU, or equal positive scores
    # of repeated text: llama-moe's check)
    sel = out >= 0
    absi = (out.long() + row_start[:n].unsqueeze(1).long()).clamp(0, lg.shape[1] - 1)
    sv = torch.where(sel, lg.gather(1, absi), torch.full_like(lg[:, :1], float("inf")))
    kth = sv.min(1).values
    full = sel.sum(1) == k
    n_eq = (valid & (lg == kth.unsqueeze(1))).sum(1)
    n_eq_sel = (sel & (sv == kth.unsqueeze(1))).sum(1)
    tied = full & (n_eq > n_eq_sel)
    rows = tied.nonzero().flatten()
    if rows.numel():
        v = lg[rows].masked_fill(~valid[rows], float("-inf"))
        # stable sort: equal scores keep column order, so ties go to the
        # lowest columns, the same on every run
        idx = v.sort(dim=1, descending=True, stable=True).indices[:, :k]
        idx = idx - row_start[rows].unsqueeze(1)
        out[rows] = idx.to(out.dtype)


# Triton path (default; VLLM_MOE_W2_TOPK_TIEFIX_IMPL=torch keeps the chunked
# torch version): one program per row reads the row once to count the
# elements equal to the k-th selected value; a tied row is rewritten in a
# second pass as {score > kth} + the lowest-column ties, the same set as the
# torch version's stable sort, without the sort or rows x columns masks
# (the torch version cost ~5% of VQ2 prefill at 31k-92k, PB1209b).
_TIEFIX_IMPL = os.getenv("VLLM_MOE_W2_TOPK_TIEFIX_IMPL", "triton")
_tie_fix_kernel = None


def _get_tie_fix_kernel():
    global _tie_fix_kernel
    if _tie_fix_kernel is not None:
        return _tie_fix_kernel
    import triton
    import triton.language as tl

    @triton.jit
    def _kern(lg_ptr, lg_stride, rs_ptr, re_ptr, out_ptr, out_stride, n_cols,
              k, KB: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        rs = tl.load(rs_ptr + row).to(tl.int64)
        re = tl.load(re_ptr + row).to(tl.int64)
        lrow = lg_ptr + row.to(tl.int64) * lg_stride
        orow = out_ptr + row.to(tl.int64) * out_stride
        j = tl.arange(0, KB)
        o = tl.load(orow + j, mask=j < k, other=-1)
        sel = o >= 0
        n_sel = tl.sum(sel.to(tl.int32), axis=0)
        absi = tl.minimum(tl.maximum(o.to(tl.int64) + rs, 0), n_cols - 1)
        sv = tl.where(sel, tl.load(lrow + absi, mask=sel, other=0.0).to(tl.float32),
                      float("inf"))
        kth = tl.min(sv, axis=0)
        n_eq_sel = tl.sum((sel & (sv == kth)).to(tl.int32), axis=0)
        if n_sel == k:
            cb = tl.arange(0, BLOCK)
            n_eq = tl.zeros((), tl.int32)
            for c0 in range(rs, re, BLOCK):
                c = c0 + cb
                x = tl.load(lrow + c, mask=c < re, other=float("-inf")).to(tl.float32)
                n_eq += tl.sum(((x == kth) & (c < re)).to(tl.int32), axis=0)
            if n_eq > n_eq_sel:
                pos = tl.zeros((), tl.int32)
                eq_seen = tl.zeros((), tl.int32)
                for c0 in range(rs, re, BLOCK):
                    c = c0 + cb
                    m = c < re
                    x = tl.load(lrow + c, mask=m, other=float("-inf")).to(tl.float32)
                    gt = m & (x > kth)
                    eq = m & (x == kth)
                    eqi = eq.to(tl.int32)
                    take = gt | (eq & (eq_seen + tl.cumsum(eqi, axis=0) <= n_eq_sel))
                    ti = take.to(tl.int32)
                    wpos = pos + tl.cumsum(ti, axis=0) - 1
                    tl.store(orow + wpos, (c - rs).to(o.dtype), mask=take & (wpos < k))
                    pos += tl.sum(ti, axis=0)
                    eq_seen += tl.sum(eqi, axis=0)

    _tie_fix_kernel = _kern
    return _kern


def tie_fix_prefill(logits: torch.Tensor, row_start: torch.Tensor,
                    row_end: torch.Tensor, out: torch.Tensor, k: int) -> None:
    n = out.shape[0]
    if (_TIEFIX_IMPL == "triton" and n > 0 and logits.is_cuda
            and logits.stride(1) == 1 and out.stride(1) == 1):
        import triton
        _get_tie_fix_kernel()[(n,)](
            logits, logits.stride(0), row_start, row_end, out, out.stride(0),
            logits.shape[1], k, KB=triton.next_power_of_2(max(k, 16)),
            BLOCK=2048, num_warps=8)
        if _STABLE_TOPK:
            _sort_topk_inplace(out)
        return
    step = max(1, _TIEFIX_CHUNK_ELEMS // max(1, logits.shape[1]))
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        _tie_fix_rows(logits[r0:r1], row_start[r0:r1], row_end[r0:r1],
                      out[r0:r1], k)
    if _STABLE_TOPK:
        _sort_topk_inplace(out)


def tie_stat_report() -> str:
    if _TIE_COUNTS is None:
        return ""
    c = _TIE_COUNTS.tolist()
    return ("top-k tie rows (cutoff inside tied zeros): prefill %d of %d long "
            "rows (%d rows), decode %d of %d long rows (%d rows)"
            % (c[0][2], c[0][1], c[0][0], c[1][2], c[1][1], c[1][0]))


# ---------------------------------------------------------------------------
# DeepSelect (vllm._deepselect_C)
# ---------------------------------------------------------------------------

# Matches the -1 fill convention used for topk_indices_buffer elsewhere.
IDX_OOB_FILL_VALUE = -1

try:
    import vllm._deepselect_C  # noqa: F401  (registers torch.ops.deep_select)
except ImportError as e:
    from vllm.logger import init_logger

    init_logger(__name__).warning(
        "Failed to import the DeepSelect extension (vllm._deepselect_C): %s", e
    )


@functools.lru_cache(maxsize=1)
def get_deep_select_stride_requirement() -> tuple[int, int]:
    """Stride alignment requirement (input, output) in bytes."""
    return torch.ops.deep_select.get_alignment_requirement()


def is_deep_select_supported(input: torch.Tensor, topk: int) -> bool:
    """Whether the kernel accepts this input (dtype/stride/topk constraints)."""
    return (
        topk <= 4096
        and input.shape[1] < 2**23
        and input.dtype in (torch.float32, torch.bfloat16)
        and input.stride(1) == 1
        and input.stride(0)
        * input.element_size()
        % get_deep_select_stride_requirement()[0]
        == 0
    )


def _get_empty_and_aligned_tensor(
    dim0: int, dim1: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Tensor with shape (dim0, dim1) whose stride(0) is 32B-aligned."""
    output_stride_requirement = get_deep_select_stride_requirement()[1] // (
        dtype.itemsize
    )
    assert output_stride_requirement > 0
    dim1_rounded = (
        (dim1 + output_stride_requirement - 1) // output_stride_requirement
    ) * output_stride_requirement
    return torch.empty((dim0, dim1_rounded), device=device, dtype=dtype)[:, :dim1]


def deep_select_topk(
    input: torch.Tensor,
    topk: int,
    end: torch.Tensor | None = None,
    output_idx: torch.Tensor | None = None,
    indices_dtype: torch.dtype = torch.int32,
) -> torch.Tensor:
    """Select the top-k indices per row of `input` with DeepSelect.

    Args:
        input: (num_rows, vocab_size), bf16 or fp32. stride(1) must be 1 and
            stride(0) must be 1024B-aligned.
        topk: Number of elements to select per row; must be <= 4096.
        end: Optional (num_rows,) int32 tensor with the exclusive right
            boundary of each row. Rows with `end[i] < topk` get their
            remaining indices filled with -1.
        output_idx: Optional preallocated (num_rows, topk) output tensor whose
            stride(0) is 32B-aligned (e.g. a slice of a wider buffer).
        indices_dtype: Output dtype when `output_idx` is not provided.

    Returns:
        The (num_rows, topk) indices tensor.

    """
    assert input.dim() == 2 and input.stride(1) == 1
    assert (
        input.stride(0) * input.element_size() % get_deep_select_stride_requirement()[0]
        == 0
    )

    num_rows = input.shape[0]
    if output_idx is None:
        output_idx = _get_empty_and_aligned_tensor(
            num_rows, topk, input.device, indices_dtype
        )
    else:
        assert output_idx.dtype == indices_dtype
        assert output_idx.shape[0] >= num_rows and output_idx.shape[1] >= topk

    torch.ops.deep_select.topk(
        input,
        topk,
        None,  # begin is not supported
        end,
        False,  # sorted_value
        False,  # sorted_index
        None,  # output_value
        output_idx,
        None,  # output_idx_offset
        IDX_OOB_FILL_VALUE,
        float("-inf"),  # value_oob_fill_value
        False,  # return_value
        False,  # abort_when_nan_found: dummy/capture passes can feed NaN
        # logits from uninitialized KV cache; the reference topk kernels do
        # not trap on NaN, and trapping would abort CUDA graph capture.
    )
    return output_idx


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


@functools.cache
def get_indexer_topk(backend: str) -> "SparseIndexerTopk":
    return SparseIndexerTopk(backend)


class SparseIndexerTopk(torch.nn.Module):
    """The sparse indexer's decode top-k stage.

    Selects among the available top-k kernels (see
    kernel_config.sparse_indexer_topk_backend) and runs the chosen one.
    """

    def __init__(self, backend: str | None = None) -> None:
        super().__init__()
        if backend is None:
            backend = (
                get_current_vllm_config().kernel_config.sparse_indexer_topk_backend
            )
        self._backend = backend
        self._is_cuda = current_platform.is_cuda()
        self._has_deep_select = self._is_cuda and (
            current_platform.is_device_capability_family(100)
        )
        self._has_flashinfer_topk = has_flashinfer()
        self._cooperative_capable = self._is_cuda and (
            current_platform.has_device_capability(90)
            and not current_platform.is_device_capability_family(120)
        )

    def resolve_backend(
        self, logits: torch.Tensor, topk_tokens: int, num_rows: int
    ) -> str:
        """Resolve the decode top-k implementation from the configured
        backend ("auto" = the pre-existing chain, or a validated explicit
        value)."""
        if self._backend == "auto":
            return self._resolve_auto(logits, topk_tokens, num_rows)

        failures: list[str] = []
        if self._backend == "cooperative":
            failures = self._cooperative_constraints(logits, topk_tokens, num_rows)
        elif self._backend == "persistent":
            if not self._is_cuda:
                failures.append("requires a CUDA platform")
            if topk_tokens not in (512, 1024, 2048):
                failures.append(
                    f"topk_tokens must be in (512, 1024, 2048), got {topk_tokens}"
                )
        elif self._backend == "deep_select":
            if not self._is_cuda:
                failures.append("requires a CUDA platform")
            elif not self._has_deep_select:
                failures.append("requires SM100a/SM103a (10.x device family)")
            elif not is_deep_select_supported(logits, topk_tokens):
                failures.append(
                    f"inputs violate DeepSelect's constraints: dtype={logits.dtype},"
                    f" stride={logits.stride()}, topk={topk_tokens}"
                )
        elif self._backend == "flashinfer":
            if not self._is_cuda:
                failures.append("requires a CUDA platform")
            if not self._has_flashinfer_topk:
                failures.append(
                    "flashinfer.topk.top_k_ragged_transform is not importable"
                )
            if logits.dtype != torch.float32 or logits.stride(1) != 1:
                failures.append(
                    f"requires fp32 logits with stride(1) == 1, got "
                    f"dtype={logits.dtype}, stride={logits.stride()}"
                )
        if failures:
            raise RuntimeError(
                f"sparse_indexer_topk_backend='{self._backend}' was requested, but: "
                + "; ".join(failures)
            )
        return self._backend

    def _resolve_auto(
        self, logits: torch.Tensor, topk_tokens: int, num_rows: int
    ) -> str:
        """The priority chain: cooperative -> persistent -> per_row.
        deep_select/flashinfer/torch are opt-in only.

        cooperative_topk is preferred whenever it is applicable, i.e. within
        its AUTO_COOPERATIVE_MAX_ROWS row limit; larger batches go to
        persistent_topk.
        """
        if not self._cooperative_constraints(logits, topk_tokens, num_rows):
            return "cooperative"
        if self._is_cuda and topk_tokens in (512, 1024, 2048):
            return "persistent"
        return "per_row"

    def _cooperative_constraints(
        self, logits: torch.Tensor, topk_tokens: int, num_rows: int
    ) -> list[str]:
        """Unmet constraints of cooperative_topk (empty when applicable)."""
        failures = []
        if not self._is_cuda:
            failures.append("requires a CUDA platform")
        if topk_tokens not in (512, 1024, 2048):
            failures.append(
                f"topk_tokens must be in (512, 1024, 2048), got {topk_tokens}"
            )
        if num_rows > AUTO_COOPERATIVE_MAX_ROWS:
            failures.append(
                f"num_rows must be <= {AUTO_COOPERATIVE_MAX_ROWS}, got {num_rows}"
            )
        if logits.stride(0) % 4 != 0:
            failures.append(
                f"logits.stride(0) must be divisible by 4, got {logits.stride(0)}"
            )
        if self._is_cuda and not self._cooperative_capable:
            failures.append("requires SM90+ and is not supported on the SM12x family")
        return failures

    @staticmethod
    def _row_ends(seq_lens: torch.Tensor, next_n: int, num_rows: int) -> torch.Tensor:
        """Per-row exclusive end offsets (int32, (num_rows,)) for top-k
        kernels that take ragged lengths (DeepSelect, FlashInfer, torch
        reference).

        seq_lens is (B, next_n) per-row effective lens for native spec decode
        and (B, 1) otherwise, in which case per-row lens are derived the same
        way as the other decode top-k kernels.
        """
        if seq_lens.numel() == num_rows:
            row_ends = seq_lens.reshape(-1)
        else:
            next_n_offsets = torch.arange(
                next_n, dtype=torch.int32, device=seq_lens.device
            )
            row_ends = (
                (seq_lens.reshape(-1, 1) - next_n + 1 + next_n_offsets)
                .clamp_(min=0)
                .reshape(-1)
            )
        assert row_ends.dtype == torch.int32
        return row_ends

    def forward(
        self,
        logits: torch.Tensor,
        seq_lens: torch.Tensor,
        next_n: int,
        topk_indices: torch.Tensor,
        topk_tokens: int,
        max_seq_len: int,
    ) -> None:
        """Run the resolved decode top-k implementation, writing into
        topk_indices (int32, -1 fill for rows shorter than topk_tokens)."""
        backend = self.resolve_backend(logits, topk_tokens, logits.shape[0])
        if _TIESTAT:
            _ends = self._row_ends(seq_lens, next_n, logits.shape[0])
            tie_stat(logits, torch.zeros_like(_ends), _ends, topk_tokens, 1)
        if backend == "deep_select":
            row_ends = self._row_ends(seq_lens, next_n, logits.shape[0])
            deep_select_topk(logits, topk_tokens, end=row_ends, output_idx=topk_indices)
        elif backend == "cooperative":
            (topk_workspace,) = current_workspace_manager().get_simultaneous(
                ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
            )
            torch.ops._C.cooperative_topk(
                logits,
                seq_lens,
                topk_indices,
                topk_workspace,
                topk_tokens,
                max_seq_len,
            )
        elif backend == "persistent":
            (topk_workspace,) = current_workspace_manager().get_simultaneous(
                ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
            )
            # persistent_topk's last argument is the host-side "max seq_len
            # across rows" bound (it gates the sampled_topk path and clamps
            # per-row lengths), not the padded row width: logits is sized to
            # max_model_len, so passing its width would incorrectly enable the
            # long-row kernels on short-context batches.
            torch.ops._C.persistent_topk(
                logits,
                seq_lens,
                topk_indices,
                topk_workspace,
                topk_tokens,
                max_seq_len,
            )
        elif backend == "flashinfer":
            # Deferred: importing flashinfer initializes CUDA at import time.
            from flashinfer.topk import top_k_ragged_transform

            row_ends = self._row_ends(seq_lens, next_n, logits.shape[0])
            offsets = torch.zeros(
                logits.shape[0], dtype=torch.int32, device=logits.device
            )
            # top_k_ragged_transform selects within [0, row_ends[i]) per
            # row and -1-fills past the row length.
            indices = top_k_ragged_transform(logits, offsets, row_ends, topk_tokens)
            topk_indices.copy_(indices)
        elif backend == "torch":
            # Debug reference: mask everything past each row's end, then topk.
            row_ends = self._row_ends(seq_lens, next_n, logits.shape[0])
            cols = torch.arange(logits.shape[1], device=logits.device)
            masked = logits.masked_fill(
                cols.unsqueeze(0) >= row_ends.unsqueeze(1), float("-inf")
            )
            indices = masked.topk(topk_tokens, dim=-1).indices
            in_range = torch.arange(topk_tokens, device=logits.device).unsqueeze(
                0
            ) < row_ends.unsqueeze(1)
            indices = torch.where(in_range, indices, -1)
            topk_indices.copy_(indices)
        else:
            assert backend == "per_row", f"unknown topk backend: {backend}"
            ops.top_k_per_row_decode(
                logits,
                next_n,
                seq_lens,
                topk_indices,
                logits.shape[0],
                logits.stride(0),
                logits.stride(1),
                topk_tokens,
            )
        if _STABLE_TOPK:
            _sort_topk_inplace(topk_indices)
