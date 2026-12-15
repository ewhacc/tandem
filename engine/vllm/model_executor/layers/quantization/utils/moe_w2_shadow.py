# SPDX-License-Identifier: Apache-2.0
"""E3 "Slipstream" shadow rows (Model Runner V2, base cache).

VLLM_MOE_W2_SHADOW_FROM=S (0 = off): in a speculative verify step, the rows
of a request with in-request index >= S are SHADOW rows. A shadow row's
routed experts that are not resident in the base pool are DROPPED - weight 0,
id redirected to a resident expert of the layer (the _apply_topp trick: the
pair is never fetched, read over PCIe or sent to the CPU, and contributes an
exact 0) - instead of being served on the miss path. Rows < S are exact.

A shadow row that dropped anything in any layer is DIRTY. Its output, and
every later row's (their attention reads its KV), is lossy, so acceptance is
truncated at each request's first dirty row: num_sampled <= index of that
row. Up to there the output is bit-identical to plain speculative decoding.
A shadow row that dropped nothing is exact and is accepted as usual
(accept-if-clean): "shadow or real" is decided after the forward.

The router still sees the shadow row's true (drifted) input, so the route
trace (VLLM_MOE_W2_ROUTE_TRACE, recorded before the drop) holds the shadow
rows' own routing: the drift measurement and the prefetch signal.

Graph-safe: persistent buffers sized at load, rewritten in place each step.

S2 (research, eager only): VLLM_MOE_W2_SHADOW_APPROX gives the dropped pairs a
cheap stand-in instead of 0, to measure how much a better shadow keeps its
routing (recall) for prefetch:
  zero (default) | keep (no drop: the exact draft rows, reference)
  fp4 | 1bit | p25 | p50 - built per call from the original FP4 checkpoint
  (VLLM_MOE_W2_SHADOW_CKPT): fp4 = the expert itself; 1bit = sign x mean|w|
  per group of 128 inputs; pNN = only the NN% neurons with the largest
  |w1_j| |w3_j| |w2_j| kept (static, per expert), the rest 0; pNNb = the
  same neurons, 1-bit.
Dropped rows stay dirty (truncated), so outputs remain those of plain spec.
"""

import os

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_FROM = int(os.getenv("VLLM_MOE_W2_SHADOW_FROM", "0") or 0)
_APPROX = os.getenv("VLLM_MOE_W2_SHADOW_APPROX", "zero")
_CKPT = os.getenv("VLLM_MOE_W2_SHADOW_CKPT", "")
_A: dict = {"files": {}, "map": None, "last": None, "n": 0}
# mask/dirty/local/req: per token row; stats (GPU int64): shadow rows,
# dirty rows, drops, steps truncated, tokens cut
_B: dict = {}
_LOG_EVERY = 500
_steps = [0]


def enabled() -> bool:
    return _FROM > 0


def alloc(max_num_tokens: int, max_num_reqs: int, device) -> None:
    if not enabled() or _B:
        return
    n = max_num_tokens
    _B["mask"] = torch.zeros(n, dtype=torch.bool, device=device)
    _B["dirty"] = torch.zeros(n, dtype=torch.bool, device=device)
    _B["local"] = torch.zeros(n, dtype=torch.int32, device=device)
    _B["req"] = torch.zeros(n, dtype=torch.int64, device=device)
    _B["host"] = torch.zeros((3, n), dtype=torch.int64, pin_memory=True)
    _B["stats"] = torch.zeros(5, dtype=torch.int64, device=device)
    _B["max_reqs"] = max_num_reqs
    _B["n"] = 0
    logger.info("moe_w2 shadow rows: verify rows >= %d drop their "
                "non-resident experts; acceptance truncated at the first "
                "dirty row", _FROM)


def set_rows(input_batch) -> None:
    """Host, before the forward: mark this step's shadow rows."""
    if not _B:
        return
    qsl = input_batch.query_start_loc_np
    nreq = input_batch.num_reqs
    ndraft = input_batch.num_draft_tokens_per_req
    N = int(qsl[nreq])
    h = _B["host"]
    if ndraft is None or N == 0:
        h[0, :N] = 0
    else:
        counts = np.diff(qsl[:nreq + 1]).astype(np.int64)
        req = np.repeat(np.arange(nreq, dtype=np.int64), counts)
        local = np.arange(N, dtype=np.int64) - np.repeat(
            qsl[:nreq].astype(np.int64), counts)
        spec = np.repeat(np.asarray(ndraft[:nreq]) > 0, counts)
        h[0, :N] = torch.from_numpy((spec & (local >= _FROM)).astype(np.int64))
        h[1, :N] = torch.from_numpy(local)
        h[2, :N] = torch.from_numpy(req)
    _B["n"] = N
    # padded rows (cudagraph size > N) keep mask 0: never shadow
    _B["mask"].zero_()
    _B["mask"][:N].copy_(h[0, :N].bool(), non_blocking=True)
    _B["local"][:N].copy_(h[1, :N], non_blocking=True)
    _B["req"][:N].copy_(h[2, :N], non_blocking=True)
    _B["dirty"].zero_()


def apply(topk_weights: torch.Tensor, topk_ids: torch.Tensor,
          slot_row: torch.Tensor):
    """In the MoE forward, before moe_align: drop shadow rows' misses."""
    T = topk_ids.shape[0]
    m = _B["mask"][:T]
    drop = (slot_row[topk_ids.long()] < 0) & m.unsqueeze(1)
    if _APPROX == "keep":
        # exact rows, but dirty like the others: same acceptance pattern
        _B["dirty"][:T].logical_or_(drop.any(dim=1))
        _B["stats"][2:3].add_(drop.sum())
        return topk_weights, topk_ids
    if _APPROX != "zero":
        _A["last"] = (drop, topk_ids.clone(), topk_weights.clone())
    _B["dirty"][:T].logical_or_(drop.any(dim=1))
    _B["stats"][2:3].add_(drop.sum())
    # first resident expert of the layer (0 if none: then one host read)
    r = torch.argmax((slot_row >= 0).to(torch.int8)).to(topk_ids.dtype)
    ids = torch.where(drop, r, topk_ids)
    w = torch.where(drop, torch.zeros_like(topk_weights), topk_weights)
    return w, ids


def truncate(num_sampled: torch.Tensor, num_rejected: torch.Tensor,
             num_reqs: int) -> None:
    """After rejection sampling: cap each request's accepted count at the
    in-request index of its first dirty row (in place)."""
    N = _B["n"]
    if N == 0 or num_reqs == 0:
        return
    dirty = _B["dirty"][:N]
    if torch.distributed.is_initialized():
        from vllm.distributed.parallel_state import get_tp_group
        tp = get_tp_group()
        if tp.world_size > 1:
            # ranks may differ in residency: a row is dirty if any rank
            # dropped one of its experts
            d = dirty.to(torch.int32)
            torch.distributed.all_reduce(
                d, op=torch.distributed.ReduceOp.MAX,
                group=tp.device_group)
            dirty = d.bool()
    local = _B["local"][:N].to(torch.int64)
    big = torch.iinfo(torch.int64).max
    val = torch.where(dirty, local, torch.full_like(local, big))
    first = torch.full((num_reqs,), big, dtype=torch.int64,
                       device=dirty.device)
    first.scatter_reduce_(0, _B["req"][:N], val, reduce="amin")
    old = num_sampled[:num_reqs]
    new = torch.minimum(old.to(torch.int64), first).to(old.dtype)
    cut = old - new
    num_rejected[:num_reqs] += cut
    num_sampled[:num_reqs].copy_(new)
    s = _B["stats"]
    s[0].add_(_B["mask"][:N].sum())
    s[1].add_(dirty.sum())
    s[3].add_((cut > 0).sum())
    s[4].add_(cut.sum())
    _steps[0] += 1
    if _steps[0] % _LOG_EVERY == 0:
        v = s.tolist()
        logger.info(
            "KPI shadow: %d shadow rows, %.1f%% dirty, %.1f drops/shadow "
            "row, %d steps truncated, %d tokens cut (cumulative, %d steps)",
            v[0], 100.0 * v[1] / max(v[0], 1), v[2] / max(v[0], 1),
            v[3], v[4], _steps[0])


# ---- S2 stand-ins (eager research path) ------------------------------------
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _ckpt_tensor(name: str):
    import json
    from safetensors import safe_open
    if _A["map"] is None:
        _A["map"] = json.load(open(os.path.join(
            _CKPT, "model.safetensors.index.json")))["weight_map"]
    fn = _A["map"][name]
    if fn not in _A["files"]:
        _A["files"][fn] = safe_open(os.path.join(_CKPT, fn), "pt")
    return _A["files"][fn].get_tensor(name)


def _fp4_matrix(layer: int, e: int, w: str, dev) -> torch.Tensor:
    base = f"layers.{layer}.ffn.experts.{e}.{w}"
    q = _ckpt_tensor(base + ".weight").view(torch.uint8).to(dev)
    sc = _ckpt_tensor(base + ".scale").view(torch.uint8).to(dev)
    nib = torch.stack((q & 0xF, q >> 4), dim=-1).flatten(-2).long()
    tab = torch.tensor(_E2M1, dtype=torch.float32, device=dev)
    v = tab[nib]                                            # [N, K]
    N, K = v.shape
    s = torch.exp2(sc.float() - 127.0)                     # [N, K/32]
    return (v.view(N, K // 32, 32) * s.unsqueeze(-1)).view(N, K)


def _stand_in(layer: int, e: int, dev):
    w1 = _fp4_matrix(layer, e, "w1", dev)                  # [I, H]
    w3 = _fp4_matrix(layer, e, "w3", dev)
    w2 = _fp4_matrix(layer, e, "w2", dev)                  # [H, I]
    if _APPROX.startswith("p") and _APPROX.endswith("b"):
        # pNNb: top NN% neurons, then 1-bit on what is kept
        frac = int(_APPROX[1:-1]) / 100.0
        imp = w1.norm(dim=1) * w3.norm(dim=1) * w2.norm(dim=0)
        keep = torch.zeros_like(imp, dtype=torch.bool)
        keep[imp.topk(max(1, int(frac * imp.numel()))).indices] = True

        def b1(w):
            N, K = w.shape
            g = w.view(N, K // 128, 128)
            return (torch.sign(g) * g.abs().mean(-1, keepdim=True)).view(N, K)
        w1 = b1(w1) * keep.unsqueeze(1)
        w3 = b1(w3) * keep.unsqueeze(1)
        w2 = b1(w2) * keep.unsqueeze(0)
    elif _APPROX == "1bit":
        def b1(w):
            N, K = w.shape
            g = w.view(N, K // 128, 128)
            return (torch.sign(g) * g.abs().mean(-1, keepdim=True)).view(N, K)
        w1, w3, w2 = b1(w1), b1(w3), b1(w2)
    elif _APPROX.startswith("p"):
        frac = int(_APPROX[1:]) / 100.0
        imp = w1.norm(dim=1) * w3.norm(dim=1) * w2.norm(dim=0)
        keep = torch.zeros_like(imp, dtype=torch.bool)
        keep[imp.topk(max(1, int(frac * imp.numel()))).indices] = True
        w1 = w1 * keep.unsqueeze(1)
        w3 = w3 * keep.unsqueeze(1)
        w2 = w2 * keep.unsqueeze(0)
    return (w1.to(torch.bfloat16), w3.to(torch.bfloat16),
            w2.to(torch.bfloat16))


def approx_add(x: torch.Tensor, y: torch.Tensor, layer_key: int) -> None:
    """After the routed output y [T, H] of a decode call: add the stand-in
    outputs of the shadow rows' dropped pairs (in place)."""
    last, _A["last"] = _A["last"], None
    if last is None or _APPROX in ("zero", "keep"):
        return
    drop, ids, w = last
    rows, ks = drop.nonzero(as_tuple=True)
    if rows.numel() == 0:
        return
    import torch.nn.functional as F
    from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
    st = moe_w2_cubit._LAYERS[layer_key]
    layer = st.get("tl_idx")
    lim = float(st.get("swiglu_limit") or 10.0)
    ex = ids[rows, ks].long()
    wt = w[rows, ks].float()
    acc = torch.zeros(y.shape, dtype=torch.float32, device=y.device)
    for e in ex.unique().tolist():
        sel = ex == e
        r = rows[sel]
        w1, w3, w2 = _stand_in(layer, e, y.device)
        xt = x[r].to(torch.bfloat16)
        g = (xt @ w1.t()).float().clamp(max=lim)
        u = (xt @ w3.t()).float().clamp(min=-lim, max=lim)
        out = (F.silu(g) * u).to(torch.bfloat16) @ w2.t()
        acc.index_add_(0, r, wt[sel].unsqueeze(1) * out.float())
        _A["n"] += 1
    y.add_(acc.to(y.dtype))
    if _A["n"] and _A["n"] % 20000 < len(ex.unique()):
        logger.info("moe_w2 shadow stand-ins (%s): %d expert calls",
                    _APPROX, _A["n"])


# S2 truth: the rejection sampler's target token at verify row 0 (= the
# real next token; the V2 id buffer's row 0 is not reliable in the trace).
# One entry per verify step, request 0 (S2 runs one request at a time),
# saved next to the route trace as <prefix>.truth.npy.
_TRUTH: list = []


def record_truth(sampled_token_ids: torch.Tensor, num_reqs: int) -> None:
    prefix = os.getenv("VLLM_MOE_W2_ROUTE_TRACE")
    if not prefix or num_reqs == 0:
        return
    if not _TRUTH:
        import atexit
        import numpy as np
        atexit.register(lambda: np.save(prefix + ".truth.npy",
                                        np.array(_TRUTH, np.int64)))
    _TRUTH.append(int(sampled_token_ids[0, 0]))
    if len(_TRUTH) % 200 == 0:
        import numpy as np
        np.save(prefix + ".truth.npy", np.array(_TRUTH, np.int64))
