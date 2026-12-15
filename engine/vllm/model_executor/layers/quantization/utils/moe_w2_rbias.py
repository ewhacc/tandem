# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cache-aware routing bias (opt-in experiment, VLLM_MOE_ROUTE_BIAS=<beta>).

Adds a bias to the expert-selection score of experts the GPU holds, so that
near-ties go to a GPU expert instead of a CPU (host-served) one. The bias
enters selection only, through the gate's e_score_correction_bias; the
combine weights still come from the unbiased scores. Strata does the same
trick. The quality cost depends on how large the GPU set is, so it is
measured per cache size, never assumed.

Per decode step, the bias of layer l is  level * beta * shape[l]:

  VLLM_MOE_ROUTE_BIAS=<beta>        maximum bias (0 = off, default)
  VLLM_MOE_ROUTE_BIAS_SET=live      (default) the experts resident at the
                                    start of each step, in either GPU pool
                                    (base or FP4 tier slot_table >= 0)
  VLLM_MOE_ROUTE_BIAS_SET=rank:<frac>
                                    a fixed set: per layer, the top <frac>
                                    of experts by the package ranking
                                    (VLLM_MOE_ROUTE_BIAS_RANK tsv) - for
                                    offline KL-vs-set-size sweeps
  VLLM_MOE_ROUTE_BIAS_SHAPE=<file>  per-layer multipliers, lines
                                    "<layer key> <mult>" (default all 1);
                                    calibrated offline per cache size
  VLLM_MOE_ROUTE_BIAS_CTL=const     (default) level 1 on decode steps
                     =wait:<w0>:<w1>
                                    level from the share of the step the GPU
                                    waits on CPU experts (EMA): 0 below w0,
                                    1 above w1, linear between. Pays the
                                    quality cost only when the CPU is the
                                    bottleneck (large batches)
                     =batch:<n0>:<n1>
                                    level from the step's token count
  VLLM_MOE_ROUTE_BIAS_PREFILL=0     (default) no bias on steps that are not
                                    decode-shaped: prefill never runs experts
                                    on the CPU, so a bias there costs quality
                                    and buys nothing (=1: bias them too, the
                                    RB1204 behaviour)

Live sets: one small elementwise op plus a foreach copy per step, in
pre_forward (after the managers drain, outside any graph). The bias
parameters are written in place, so captured graphs and the router keep
their pointers. The wait signal is the CPU path's GPU-side wait counter,
copied to pinned memory without a sync and read one step late.
"""

import os
import re
import time

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_BETA = float(os.environ.get("VLLM_MOE_ROUTE_BIAS", "0") or 0)
_SET = os.environ.get("VLLM_MOE_ROUTE_BIAS_SET", "live") or "live"
_CTL = os.environ.get("VLLM_MOE_ROUTE_BIAS_CTL", "const") or "const"
_PREFILL = os.environ.get("VLLM_MOE_ROUTE_BIAS_PREFILL", "0") == "1"
_EMA = float(os.environ.get("VLLM_MOE_ROUTE_BIAS_EMA", "0.1"))
_LOG_EVERY = int(os.environ.get("VLLM_MOE_ROUTE_BIAS_LOG", "2000"))


class _S:
    armed = False
    live = True
    params: list = []
    rows = None      # layer keys (device, long) of the biased layers
    bias0 = None     # [K, E] original biases
    new = None       # [K, E] scratch
    scale = None     # [K, 1] beta * shape (device)
    mask = None      # fixed set (rank mode)
    level = -1.0     # level last applied
    lo = hi = 0.0
    # wait controller
    wbuf = None      # pinned [2] int64: (wait ns, waits) one step late
    w_prev = None
    t_prev = 0.0
    ema = 0.0
    steps = 0
    lv_sum = 0.0


def enabled() -> bool:
    return _BETA != 0.0


def _load_shape(keys) -> torch.Tensor:
    shape = torch.ones(len(keys))
    path = os.environ.get("VLLM_MOE_ROUTE_BIAS_SHAPE", "")
    if path:
        pos = {k: i for i, k in enumerate(keys)}
        with open(path) as f:
            for ln in f:
                if ln.startswith("#") or not ln.strip():
                    continue
                li, m = ln.split()[:2]
                if int(li) in pos:
                    shape[pos[int(li)]] = float(m)
    return shape


def arm(model, btier, ftier=None) -> None:
    """Collect each MoE layer's e_score_correction_bias. Once, before any
    graph capture."""
    if not enabled() or _S.armed or btier is None:
        return
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
    tl_to_key = {st.get("tl_idx"): key
                 for key, st in moe_w2_cubit._LAYERS.items()
                 if st.get("tl_idx") is not None}
    pat = re.compile(r"\.layers\.(\d+)\.(?:mlp|ffn)\.gate\."
                     r"e_score_correction_bias$")
    found = {}
    for name, p in model.named_parameters():
        m = pat.search(name)
        if m is None:
            continue
        key = tl_to_key.get(int(m.group(1)))
        if key is None or key >= btier.n_layers or p.dim() != 1:
            continue
        found[key] = p
    if not found:
        logger.warning("moe_w2 ROUTE_BIAS: no router biases found - off")
        return
    keys = sorted(found)
    dev = btier.dev
    _S.params = [found[k].data for k in keys]
    _S.rows = torch.tensor(keys, dtype=torch.long, device=dev)
    _S.bias0 = torch.stack([t.detach().float().clone() for t in _S.params])
    _S.new = torch.empty_like(_S.bias0)
    shape = _load_shape(keys)
    _S.scale = (shape * _BETA).to(dev).unsqueeze(1)
    E = _S.bias0.shape[1]
    if _CTL != "const":
        kind, lo, hi = _CTL.split(":")
        _S.lo, _S.hi = float(lo), float(hi)
        # CTL=wait: the CPU path arms after this (post_kv_init order), so its
        # wait counter is looked up at the first step (_wait_level)
    if _SET.startswith("rank:"):
        frac = float(_SET.split(":", 1)[1])
        path = (os.getenv("VLLM_MOE_ROUTE_BIAS_RANK", "")
                or os.getenv("VLLM_MOE_W2_BASE_RAM_RANK", ""))
        n_top = max(0, min(E, round(frac * E)))
        mask = torch.zeros(len(keys), E, dtype=torch.bool)
        pos = {k: i for i, k in enumerate(keys)}
        with open(path) as f:
            for ln in f:
                if ln.startswith("#") or not ln.strip():
                    continue
                li, rk, ei = (int(x) for x in ln.split()[:3])
                if li in pos and rk < n_top:
                    mask[pos[li], ei] = True
        _S.live = False
        _S.mask = mask.to(dev)
        what = f"a fixed set, top {n_top} of {E} experts per layer ({path})"
    else:
        _S.live = True
        what = f"the live GPU-resident set ({E} experts)"
    logger.info("moe_w2 ROUTE_BIAS: beta %.4f on %s, %d layers, shape %s, "
                "control %s, prefill %s", _BETA, what, len(keys),
                "flat" if not os.environ.get("VLLM_MOE_ROUTE_BIAS_SHAPE")
                else f"{shape.min():.2f}-{shape.max():.2f}", _CTL,
                "on" if _PREFILL else "off")
    _S.armed = True
    if not _S.live and _CTL == "const" and _PREFILL:
        _apply(_S.mask, 1.0)    # fixed set, fixed level: once


def _apply(mask: torch.Tensor | None, level: float) -> None:
    if mask is None or level <= 0.0:
        torch._foreach_copy_(_S.params, list(_S.bias0.unbind(0)))
    else:
        torch.addcmul(_S.bias0, mask.to(_S.bias0.dtype), _S.scale * level,
                      out=_S.new)
        torch._foreach_copy_(_S.params, list(_S.new.unbind(0)))
    _S.level = level


def _wait_level() -> float:
    from vllm.model_executor.layers.quantization.utils import moe_w2_cpu
    if _S.wbuf is None:
        if not moe_w2_cpu.on() or getattr(moe_w2_cpu._S, "wait", None) is None:
            return 0.0      # no CPU experts: nothing for the bias to relieve
        _S.wbuf = torch.zeros(2, dtype=torch.int64, pin_memory=True)
        logger.info("moe_w2 ROUTE_BIAS: wait controller on (%s)", _CTL)
        _S.wbuf.copy_(moe_w2_cpu._S.wait, non_blocking=True)
        _S.t_prev = time.perf_counter()
        return _ramp(_S.ema)    # first sample is the baseline, not a delta
    now = time.perf_counter()
    cur = _S.wbuf.tolist()          # copied last step (pinned, no sync)
    _S.wbuf.copy_(moe_w2_cpu._S.wait, non_blocking=True)
    if _S.w_prev is not None:
        dt = now - _S.t_prev
        if 0.0 < dt < 1.0:          # longer = idle gap, not a load signal
            share = max(0.0, (cur[0] - _S.w_prev[0]) / 1e9 / dt)
            _S.ema += _EMA * (min(share, 1.0) - _S.ema)
    _S.w_prev, _S.t_prev = cur, now
    return _ramp(_S.ema)


def _ramp(x: float) -> float:
    if _S.hi <= _S.lo:
        return 1.0 if x >= _S.lo else 0.0
    return min(1.0, max(0.0, (x - _S.lo) / (_S.hi - _S.lo)))


def update(btier, ftier=None, n_tokens: int = 0, decode: bool = True) -> None:
    """Per step, after the managers drain: bias toward this step's
    resident set, at the controller's level."""
    if not _S.armed:
        return
    if _CTL.startswith("wait"):
        level = _wait_level()
    elif _CTL.startswith("batch"):
        level = _ramp(float(n_tokens))
    else:
        level = 1.0
    if not decode and not _PREFILL:
        level = 0.0
    level = round(level * 16) / 16      # few distinct levels
    _S.steps += 1
    _S.lv_sum += level
    if _LOG_EVERY and _S.steps % _LOG_EVERY == 0:
        logger.info("moe_w2 ROUTE_BIAS: mean level %.3f over the last %d "
                    "steps (wait share EMA %.3f)", _S.lv_sum / _LOG_EVERY,
                    _LOG_EVERY, _S.ema)
        _S.lv_sum = 0.0
    if not _S.live:
        if level != _S.level:
            _apply(_S.mask, level)
        return
    if level <= 0.0:
        if _S.level != 0.0:
            _apply(None, 0.0)
        return
    mask = btier.slot_table.index_select(0, _S.rows) >= 0
    if ftier is not None and ftier is not btier \
            and ftier.slot_table.shape == btier.slot_table.shape:
        mask |= ftier.slot_table.index_select(0, _S.rows) >= 0
    _apply(mask, level)
