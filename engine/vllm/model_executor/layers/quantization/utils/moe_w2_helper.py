# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""E2 helper GPU: the CPU engine's missed routes computed on a second GPU.

VLLM_MOE_W2_CPU_HELPER=<device index> (with VLLM_MOE_W2_CPU=1) keeps the
CPU engine's protocol (moe_w2_cpu: pinned request block, doorbell, ack) and
replaces its compute. Every base layer's 2-bit slot rows are copied to the
helper GPU at arm time (the same pinned rows the CPU engine reads; ~73 GiB
for DS4-Flash). Per (layer, token bucket) one CUDA graph on the helper
reads the pinned block, computes the masked routes (non-masked routes get
weight 0 and a dummy expert), and writes y back to the pinned block. The
engine's master thread launches the graph when the doorbell rings and
queues the ack as a stream write after it, so no host thread waits.

Warm-set mode (VLLM_MOE_W2_HELPER_GB=<GiB>): the helper holds a FIXED slice
of the package ranking (VLLM_MOE_W2_BASE_RAM_RANK, global greedy order) and
runs next to the CPU engine instead of replacing it. The slice skips the
first VLLM_MOE_W2_HELPER_SKIP experts (default: the main GPU pool's slot
count, the main cache's likely working set) and takes as many as fit in
HELPER_GB. Per decode layer the main GPU's misses split three ways: helper
experts to the helper (own pinned mask, y and doorbell), the rest to the
CPU engine (and its DIRECT link share). Vector-code planes (VLLM_MOE_W2_VQ)
decode on the helper with moe_w2_vq.
"""

import ctypes
import os

import torch
import triton
import triton.language as tl

from vllm.logger import init_logger

logger = init_logger(__name__)

# HF1207c: the combine tail (zeros + where + index_copy + sum, ~10 small
# kernels in every helper graph) as two deterministic kernels (no atomics,
# so graph replays stay bit-identical). 0 = the old torch chain.
_FUSED = os.getenv("VLLM_MOE_W2_HELPER_FUSED", "1") == "1"
# HF1207h: the graph front (route mask/where/hmap ops, x quant + slot gather)
# as two launches; needs _FUSED. 0 = the torch chain.
_FRONT = _FUSED and os.getenv("VLLM_MOE_W2_HELPER_FRONT", "1") == "1"


@triton.jit
def _inv_kernel(sorted_ptr, inv_ptr, n_slots, n_routes, BLOCK: tl.constexpr):
    """inv[route] = its slot in moe_align's sorted order (padding skipped);
    inv starts at -1 (routes with no slot)."""
    s = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = s < n_slots
    r = tl.load(sorted_ptr + s, mask=m, other=n_routes)
    tl.store(inv_ptr + r, s, mask=m & (r < n_routes))


@triton.jit
def _combine_kernel(c2_ptr, inv_ptr, w_ptr, ids_ptr, y_addr, H, E,
                    KC: tl.constexpr, BLOCK: tl.constexpr,
                    PEER: tl.constexpr):
    """y[t] = sum_k c2[inv[t, k]] * w[t, k] in fp32, k in order; routes of
    the dummy expert E (not this engine's) or without a slot add 0.
    y_addr: a device address, local or (PEER) the main GPU's memory over
    P2P; PEER fences the stores system-wide before the stream's ack."""
    y_ptr = y_addr.to(tl.pointer_type(tl.float32))
    t = tl.program_id(0)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = h < H
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(KC):
        s = tl.load(inv_ptr + t * KC + k)
        e = tl.load(ids_ptr + t * KC + k)
        wt = tl.load(w_ptr + t * KC + k).to(tl.float32)
        ok = (s >= 0) & (e != E)
        v = tl.load(c2_ptr + tl.maximum(s, 0).to(tl.int64) * H + h,
                    mask=m & ok, other=0.0).to(tl.float32)
        acc += v * wt
    tl.store(y_ptr + t * H + h, acc, mask=m)
    if PEER:
        tl.inline_asm_elementwise("fence.sc.sys;\n\tmov.b32 $0, $1;",
                                  "=r,r", [t], dtype=tl.int32,
                                  is_pure=False, pack=1)


@triton.jit
def _route_prep_kernel(ids_ptr, w_ptr, msk_ptr, hmap_ptr, ids_o, w_o, n, E,
                       nl, POOL: tl.constexpr, BLOCK: tl.constexpr):
    """The request block's routes -> this engine's (ids, w) in one launch:
    masked-off routes get weight 0 and the dummy id; held routes map to
    their row (fixed slice: hmap; POOL: expert ids, rows looked up later)."""
    j = tl.arange(0, BLOCK)
    m = j < n
    e = tl.minimum(tl.maximum(tl.load(ids_ptr + j, mask=m, other=0), 0), E)
    on = tl.load(msk_ptr + j, mask=m, other=0) != 0
    if POOL:
        loc = e
        dummy = E
    else:
        loc = tl.load(hmap_ptr + e, mask=m, other=0)
        dummy = nl
    tl.store(ids_o + j, tl.where(on, loc, dummy), mask=m)
    tl.store(w_o + j, tl.where(on, tl.load(w_ptr + j, mask=m, other=0.0),
                               0.0), mask=m)


def _enable_peer(src: int, dst: int) -> bool:
    """Let device src's kernels store into device dst's memory (P2P)."""
    if src == dst or not torch.cuda.can_device_access_peer(src, dst):
        return False
    cu = ctypes.CDLL("libcuda.so.1")
    with torch.cuda.device(src):
        torch.cuda.current_stream()           # src's primary context current
        dev, peer = ctypes.c_int(), ctypes.c_void_p()
        if cu.cuDeviceGet(ctypes.byref(dev), dst) != 0:
            return False
        if cu.cuDevicePrimaryCtxRetain(ctypes.byref(peer), dev) != 0:
            return False
        r = cu.cuCtxEnablePeerAccess(peer, 0)
    return r in (0, 704)    # 704: CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED

# M3: VLLM_MOE_W2_HELPER_ROCM=<HIP device list> - helper GPUs driven by a
# standalone daemon (moe_w2_helper_rocm.py, full FP4 only) from another
# torch build (VLLM_MOE_W2_HELPER_PYTHON); the indices are the daemon's
# own (not this process's CUDA devices)
_ROCM = os.getenv("VLLM_MOE_W2_HELPER_ROCM", "").strip()
_DEV = os.getenv("VLLM_MOE_W2_CPU_HELPER", "").strip() or _ROCM
BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)


def enabled() -> bool:
    return _DEV != ""


def rocm() -> bool:
    return _ROCM != ""


# M3s: in VLLM_MOE_W2_HELPER_ROCM, "c<N>" = an NVIDIA GPU (physical index N)
# under the same standalone daemon, run by this interpreter (CUDA torch);
# encoded as CUDA_BASE + N in devices()
CUDA_BASE = 100


def scale() -> int:
    """VLLM_MOE_W2_HELPER_SCALE=K (speed only, WRONG OUTPUT): every helper
    card stands for K cards. Experts are dealt to all K x G cards; a real
    card holds and computes only its own card's share, the other shares are
    dropped (neither the main GPU nor the CPU computes them)."""
    return max(1, int(os.getenv("VLLM_MOE_W2_HELPER_SCALE", "1")))


def _rank_share(v: list) -> list:
    """Helper daemons under plain tensor parallel (experts sliced, EP off):
    each rank drives its own cards, every W-th of the list."""
    if not rocm():
        return v
    from vllm.model_executor.layers.quantization.utils import moe_w2_ep
    w, r = moe_w2_ep.tp_ids()
    return v[r::w] if w > 1 and not moe_w2_ep.active() else v


def devices() -> list:
    """Helper device indices (VLLM_MOE_W2_CPU_HELPER, comma list: a helper
    group; RG1207 multi-helper, each device holds its own share;
    VLLM_MOE_W2_HELPER_ROCM: the daemons' device indices, c<N> = CUDA)."""
    out = []
    for d in _DEV.split(","):
        d = d.strip()
        if d:
            out.append(CUDA_BASE + int(d[1:]) if d[0] in "cC" else int(d))
    return _rank_share(out)


def warm_gbs() -> list:
    """GiB per helper device: VLLM_MOE_W2_HELPER_GB is one value per device
    (comma list) or one value for every device."""
    v = [float(x) for x in
         (os.getenv("VLLM_MOE_W2_HELPER_GB", "0") or "0").split(",")]
    n = max(len(devices()), 1)
    return v * n if len(v) == 1 else _rank_share(v)


def warm_gb() -> float:
    """The helper group's total GiB."""
    return sum(warm_gbs())


def partition(sets: list, keys, n_experts: int, caps: list) -> list:
    """Split each layer's helper experts over the group's devices in
    ranking order, in proportion to capacity (caps), so every device gets
    its share of hot and cold experts. Returns per device a sets list."""
    G = len(caps)
    if G == 1:
        return [sets]
    rank = ranking(keys, n_experts)
    tot = sum(caps)
    out = [[[] for _ in keys] for _ in range(G)]
    for i, k in enumerate(keys):
        held = set(sets[i])
        cnt = [0] * G
        for e in rank[k]:
            if e not in held:
                continue
            g = min(range(G), key=lambda j: (cnt[j] + 1) * tot / caps[j])
            out[g][i].append(e)
            cnt[g] += 1
    return [[sorted(x) for x in d] for d in out]


def split_mode() -> bool:
    """VLLM_MOE_W2_HELPER_SPLIT=alt: the helper OWNS every other expert of
    the ranking's top 2n (ranks 2, 4, ...; n = what fits in HELPER_GB) and
    computes all decode routes to them, resident or not; the main GPU drops
    those routes (moe_w2_ep-style remap) and caches only the others, so the
    two GPUs split the hot set evenly and never hold the same expert.
    Default (unset): the helper takes only the main GPU's misses on a
    fixed slice after the main cache's share."""
    return os.getenv("VLLM_MOE_W2_HELPER_SPLIT", "") in ("alt", "dyn")


def dynamic() -> bool:
    """VLLM_MOE_W2_HELPER_SPLIT=dyn: alt split as the start layout, then
    the helper is a cache of the experts the main GPU does not serve,
    exclusive with it (moe_w2_cpu._DynHelper swaps by decayed counts of the
    routes the main GPU missed)."""
    return os.getenv("VLLM_MOE_W2_HELPER_SPLIT", "") == "dyn"


def remap(own: torch.Tensor, fb: torch.Tensor, topk_weights: torch.Tensor,
          topk_ids: torch.Tensor):
    """Split mode, main GPU side, from this call's ownership snapshot `own`
    ([E] i32, nonzero = helper's): -> (weights with the helper's routes
    zeroed, ids with them pointed at the layer's fallback main expert `fb`,
    expert_map with the helper's experts -1). Same contract as
    moe_w2_ep.remap."""
    E = own.shape[0]
    ar = torch.arange(E, dtype=torch.int32, device=own.device)
    emap = torch.where(own == 0, ar, torch.full_like(ar, -1))
    mine = own[topk_ids.long()] == 0
    w = torch.where(mine, topk_weights, torch.zeros_like(topk_weights))
    i = torch.where(mine, topk_ids, fb.to(topk_ids.dtype))
    return w, i, emap


def _rank_entries(keys, n_experts: int) -> list:
    path = os.getenv("VLLM_MOE_W2_BASE_RAM_RANK", "")
    if not path or not os.path.exists(path):
        raise RuntimeError("VLLM_MOE_W2_HELPER_GB needs the package ranking "
                           "(VLLM_MOE_W2_BASE_RAM_RANK)")
    ks = set(keys)
    ent = []
    with open(path) as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip():
                continue
            li, _rk, ei, c = ln.split()[:4]
            li, ei = int(li), int(ei)
            if li in ks and 0 <= ei < n_experts:
                ent.append((-int(c), li, ei))
    ent.sort()
    return ent


def ranking(keys, n_experts: int) -> dict:
    """Layer key -> its experts, most-routed first (package ranking)."""
    out = {k: [] for k in keys}
    for _c, li, ei in _rank_entries(keys, n_experts):
        out[li].append(ei)
    return out


def warm_sets(keys, n_experts: int, slot_bytes: int, skip: int,
              allow=None) -> list:
    """Per layer key (in `keys` order) the helper's expert ids: the global
    ranking (tsv `layer rank expert count`, count desc) minus its first
    `skip` entries, as many as fit in VLLM_MOE_W2_HELPER_GB. allow(li, ei)
    (tensor parallel, moe_w2_ep): only this rank's experts are candidates."""
    ent = _rank_entries(keys, n_experts)
    if allow is not None:
        ent = [t for t in ent if allow(t[1], t[2])]
    n = int(warm_gb() * scale() * 2**30 // slot_bytes)
    band = os.getenv("VLLM_MOE_W2_HELPER_BAND", "").strip()
    if split_mode() and band:
        # VLLM_MOE_W2_HELPER_BAND=<rank> (alt split, test): the helper owns
        # the n ranking entries from that global rank on (0 = the hottest),
        # exclusively, instead of every other one of the top 2n
        take = ent[int(band):int(band) + n]
    else:
        take = ent[1:2 * n:2] if split_mode() else ent[skip:skip + n]
    sets = {k: [] for k in keys}
    for _c, li, ei in take:
        sets[li].append(ei)
    return [sorted(sets[k]) for k in keys]


class Helper:
    """GPU-resident experts + one captured graph per (layer, bucket)."""

    def __init__(self, S, host, slot_bytes: int, off_s13: int, off_c2: int,
                 off_s2: int, H: int, I: int, E: int, kcap: int, tcap: int,
                 limit, sets=None, fetch=None, msk=None, y=None, vq=None,
                 pool_rows=0, tier="w2", y_peer=None, dev=None):
        """sets (warm-set mode): per layer the expert ids held here, filled
        through fetch(i, ids) -> host row tensors; msk / y: the helper's own
        pinned mask and output blocks (default S.msk / S.y). vq: the raw
        e4m3 pattern table (numpy u8) for vector-code planes. pool_rows > 0
        (dynamic mode): one row pool shared by all layers, hmap[i] maps a
        route id to its pool row (pool_rows = not held); rows change at run
        time through load_row / publish / unpublish. tier="w4" (HF1207,
        full FP4): the rows are FP4 tier slots ([fp4_13|sc13|fp4_2|sc2],
        offsets off4_*) computed by the native moe_w4 mma kernel; same
        descriptor layout as the w2 rows, only the kernel differs.
        y_peer ([n, tcap, H] f32 on the main GPU, fused combine only): the
        combine stores y there over P2P instead of the pinned y block;
        self.y_peer stays None when P2P can't be enabled."""
        from vllm.model_executor.layers.quantization.utils import (
            moe_w2_cubit, moe_w2_triton)
        # vLLM tracks the current stream itself (patched set_stream); the
        # helper's capture context would leave it on the helper's stream
        from vllm.utils import torch_utils
        tls = torch_utils._current_stream_tls
        prev_stream = getattr(tls, "value", None)
        self.S, self.H, self.I, self.E = S, H, I, E
        self.msk_h = S.msk if msk is None else msk
        self.y_h = S.y if y is None else y
        self.sets = sets
        self.kcap, self.limit = kcap, limit
        self.slot_bytes = slot_bytes
        self.offs = (0, off_s13, off_c2, off_s2)
        self.tier = tier
        if tier == "w4" and vq is not None:
            raise ValueError("helper: FP4 rows and vector codes exclude "
                             "each other")
        self.dev = torch.device(
            f"cuda:{devices()[0] if dev is None else int(dev)}")
        self.y_peer = None
        if (y_peer is not None and _FUSED
                and _enable_peer(self.dev.index, y_peer.device.index)):
            self.y_peer = y_peer
        self.buckets = [b for b in BUCKETS if b <= tcap]
        if self.buckets[-1] != tcap:
            self.buckets.append(tcap)
        with torch.cuda.device(self.dev):
            self.planes = []
            # per layer: route id -> row here (n_l = dummy), desc-build
            # residency (dummy reads as FP4-resident: its pairs get m=0)
            self.hmap, self.noslots, self.nrows = [], [], []
            self.pool_rows = pool_rows
            if pool_rows:
                N = pool_rows
                pl = torch.empty((N, slot_bytes), dtype=torch.uint8,
                                 device=self.dev)
                self.row_of = {}          # (layer idx, expert) -> pool row
                r = 0
                for i, ids in enumerate(sets):
                    for j in range(0, len(ids), 32):
                        rows = fetch(i, ids[j:j + 32])
                        for k, row in enumerate(rows):
                            pl[r].copy_(row)
                            self.row_of[(i, ids[j + k])] = r
                            r += 1
                self.free_rows = list(range(N - 1, r - 1, -1))
                self.pool = pl
                for i in range(len(sets)):
                    self.planes.append(pl.view(-1))
                    self.nrows.append(N)
            elif sets is None:
                for p in host:
                    buf = (ctypes.c_uint8 * (E * slot_bytes)).from_address(p)
                    self.planes.append(torch.frombuffer(buf, dtype=torch.uint8)
                                       .to(self.dev))
                    self.nrows.append(E)
            else:
                for i, ids in enumerate(sets):
                    n = len(ids)
                    pl = torch.empty((max(n, 1), slot_bytes), dtype=torch.uint8,
                                     device=self.dev)
                    for j in range(0, n, 32):
                        rows = fetch(i, ids[j:j + 32])
                        for r, row in enumerate(rows):
                            pl[j + r].copy_(row)
                    self.planes.append(pl.view(-1))
                    self.nrows.append(n)
            for n in self.nrows:
                hm = torch.full((E + 1,), n, dtype=torch.int32)
                if pool_rows:
                    li = len(self.hmap)
                    for e in sets[li]:
                        hm[e] = self.row_of[(li, e)]
                elif sets is None:
                    hm[:E] = torch.arange(E, dtype=torch.int32)
                else:
                    ids = sets[len(self.hmap)]
                    if ids:
                        hm[torch.tensor(ids)] = torch.arange(
                            n, dtype=torch.int32)
                self.hmap.append(hm.to(self.dev))
                if pool_rows and self.noslots:
                    self.noslots.append(self.noslots[0])
                    continue
                ns = torch.full((n + 1,), -1, dtype=torch.int32)
                ns[n] = 0
                self.noslots.append(ns.to(self.dev))
            self.fill_stream = torch.cuda.Stream(device=self.dev)
            self.native = False
            if vq is not None:
                from vllm.model_executor.layers.quantization.utils import (
                    moe_w2_vq)
                P = vq.size // 8
                self.vq_tab = torch.from_numpy(vq.copy()).view(P, 8).to(self.dev)
                cap = torch.cuda.get_device_capability(self.dev)
                dot = os.getenv("VLLM_MOE_W2_MMA_DOT", "auto").lower()
                if dot not in ("e4m3", "f16"):
                    dot = "e4m3" if cap == (8, 9) or cap[0] == 12 else "f16"
                vfns = moe_w2_vq.make_launchers((H, I), P, tiers=("vq",),
                                                dot=dot)
                worst = moe_w2_vq.self_test(vfns, P)
                self.fns = {}
                for (_t, K), fn in vfns.items():
                    self.fns[("w2", K)] = (
                        lambda d, n_rows, pairs, stream, f=fn:
                        f(d, self.vq_tab, n_rows, pairs, stream))
                self.native = True
                self.kind = f"VQ {dot}, parity {max(worst.values()):.1e}"
                self.pf = self._prefill_launchers(moe_w2_vq, H, I, P, dot)
            else:
                self.pf = None
                self.fns = moe_w2_triton.make_launchers(
                    (H, I), fp8=(moe_w2_triton.dot_mode() == "fp8"))
                self.kind = "Triton"
            if vq is None and os.getenv("VLLM_MOE_W2_MMA", "1") == "1":
                from vllm.model_executor.layers.quantization.utils import (
                    moe_w2_mma)
                if moe_w2_mma.supported():
                    # NVRTC decode kernel loaded into this device's context
                    self.fns.update(moe_w2_mma.make_launchers(
                        (H, I), fallback=self.fns))
                    self.native = True
                    self.kind = "mma.sync"
            if tier == "w4":
                if ("w4", H) not in self.fns or not getattr(
                        self.fns[("w4", H)], "native", False):
                    raise RuntimeError("helper: FP4 rows need the native "
                                       "moe_w4 mma kernel (SM80+, "
                                       "VLLM_MOE_W2_MMA=1)")
                self.kind = "mma.sync FP4"
            self.xd = torch.zeros((tcap, H), dtype=torch.bfloat16,
                                  device=self.dev)
            self.ids = torch.zeros(tcap * kcap, dtype=torch.int32,
                                   device=self.dev)
            self.w = torch.zeros(tcap * kcap, dtype=torch.float32,
                                 device=self.dev)
            self.msk = torch.zeros(tcap * kcap, dtype=torch.int32,
                                   device=self.dev)
            self.ids_f = torch.zeros(tcap * kcap, dtype=torch.int32,
                                     device=self.dev)
            self.w_f = torch.zeros(tcap * kcap, dtype=torch.float32,
                                   device=self.dev)
            self.stream = torch.cuda.Stream(device=self.dev)
            self.cubit = moe_w2_cubit
            # eager warmup (Triton JIT) on every bucket, then capture
            for b in self.buckets:
                self._body(0, b)
            torch.cuda.synchronize(self.dev)
            pool = torch.cuda.graph_pool_handle()
            self.graphs = []
            for i in range(len(self.planes)):
                for b in self.buckets:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=self.stream):
                        self._body(i, b)
                    self.graphs.append(g)
            torch.cuda.synchronize(self.dev)
            cu = ctypes.CDLL("libcuda.so.1")
            ctx = ctypes.c_void_p()
            cu.cuCtxGetCurrent(ctypes.byref(ctx))
            self.ctx = ctx.value
        tls.value = prev_stream
        self.execs = [g.raw_cuda_graph_exec() for g in self.graphs]
        # token count -> bucket index
        self.bucket_of = [0] * (tcap + 1)
        j = 0
        for t in range(1, tcap + 1):
            while self.buckets[j] < t:
                j += 1
            self.bucket_of[t] = j
        logger.info("moe_w2 helper GPU %s armed (%s decode): %d layers, "
                    "%d experts (%.1f GiB of rows%s), %d graphs (buckets %s)",
                    self.dev, self.kind, len(self.planes), self._held(),
                    self._held() * slot_bytes / 2**30,
                    "" if sets is None else (
                        f", dynamic pool of {pool_rows}" if pool_rows
                        else ", fixed warm set"),
                    len(self.graphs), self.buckets)

    def _held(self) -> int:
        return len(self.row_of) if self.pool_rows else sum(self.nrows)

    def load_row(self, row: int, src: torch.Tensor) -> None:
        """Copy one host row into a pool row nothing maps (dynamic mode)."""
        with torch.cuda.device(self.dev), torch.cuda.stream(self.fill_stream):
            self.pool[row].copy_(src, non_blocking=True)

    def sync_loads(self) -> None:
        self.fill_stream.synchronize()

    def publish(self, i: int, e: int, row: int) -> None:
        """Map route (layer i, expert e) to its loaded pool row; call after
        sync_loads and before the main side marks e as the helper's."""
        self.row_of[(i, e)] = row
        with torch.cuda.device(self.dev), torch.cuda.stream(self.fill_stream):
            self.hmap[i][e:e + 1].fill_(row)
        self.fill_stream.synchronize()

    def unpublish(self, i: int, e: int) -> int:
        """Unmap (layer i, expert e) -> its row, now free. Only once no
        in-flight step can still route e here."""
        row = self.row_of.pop((i, e))
        with torch.cuda.device(self.dev), torch.cuda.stream(self.fill_stream):
            self.hmap[i][e:e + 1].fill_(self.pool_rows)
        self.fill_stream.synchronize()
        return row

    def _body(self, i: int, T: int) -> None:
        S, kc, E = self.S, self.kcap, self.E
        n = T * kc
        self.xd[:T].copy_(S.x[i, :T], non_blocking=True)
        self.ids[:n].copy_(S.ids[i, :n], non_blocking=True)
        self.w[:n].copy_(S.w[i, :n], non_blocking=True)
        self.msk[:n].copy_(self.msk_h[i, :n], non_blocking=True)
        nl = self.nrows[i]
        if _FRONT:
            # HF1207h: mask/where/hmap ops -> one launch
            _route_prep_kernel[(1,)](
                self.ids, self.w, self.msk, self.hmap[i], self.ids_f,
                self.w_f, n, E, nl, POOL=bool(self.pool_rows),
                BLOCK=triton.next_power_of_2(n))
            w, ids = self.w_f[:n].view(T, kc), self.ids_f[:n].view(T, kc)
            if self.pool_rows:
                y = self._forward(self.xd[:T], w, ids, self.planes[i], E,
                                  self.noslots[i], rowmap=self.hmap[i],
                                  nrow=nl, out=self.y_peer, li=i)
            else:
                y = self._forward(self.xd[:T], w, ids, self.planes[i], nl,
                                  self.noslots[i], out=self.y_peer, li=i)
            if y is not None:
                self.y_h[i, :T].copy_(y, non_blocking=True)
            return
        on = self.msk[:n] != 0
        w = torch.where(on, self.w[:n], 0.0).view(T, kc)
        if self.pool_rows:
            # align on expert ids (moe_align takes < 1024 experts), then
            # point each block at its pool row
            ids = torch.where(on, self.ids[:n].clamp(0, E), E).view(T, kc)
            y = self._forward(self.xd[:T], w, ids, self.planes[i], E,
                              self.noslots[i], rowmap=self.hmap[i], nrow=nl,
                              out=self.y_peer, li=i)
        else:
            loc = self.hmap[i][self.ids[:n].clamp(0, E).long()]
            ids = torch.where(on, loc, nl).view(T, kc)
            y = self._forward(self.xd[:T], w, ids, self.planes[i], nl,
                              self.noslots[i], out=self.y_peer, li=i)
        if y is not None:
            self.y_h[i, :T].copy_(y, non_blocking=True)

    def _prefill_launchers(self, vqm, H: int, I: int, P: int, dot: str):
        """RG1208d: the main GPU's VQ prefill kernels on this device (32-row
        pairs: the smem decode-once kernel when e4m3, else vqmc8), boot
        parity-tested. -> (mblock, smem rows, smem tokens) or None (prefill
        then runs the 4-row decode kernel)."""
        from vllm.model_executor.layers.quantization.utils import (
            moe_w2_cubit as cb)
        if (os.getenv("VLLM_MOE_W2_HELPER_PREFILL", "1") != "1"
                or os.getenv("VLLM_MOE_W2_HELPER_PREFILL_MC", "1") != "1"):
            return None
        try:
            pcfg = tuple(int(v) for v in os.getenv(
                "VLLM_MOE_W2_VQ_PREFILL_CFG", "4,2,1,4").split(","))
            pf = vqm.make_launchers((H, I), P, cfg=pcfg, tiers=("vqmc8",),
                                    dot=dot)
            if dot == "e4m3" and cb._VQ_SMEM:
                pf.update(vqm.make_launchers_smem(
                    (H, I), P, sa64=(cb._G1 % 64 == 0 and cb._G2 % 64 == 0)))
            worst = vqm.self_test(pf, P)
        except Exception as e:  # noqa: BLE001 - decode kernel fallback
            logger.warning("moe_w2 helper %s: prefill kernels unavailable "
                           "(%s); prefill uses the decode kernel", self.dev, e)
            return None
        for (t, K), fn in pf.items():
            self.fns[("w2vqs" if t == "vqs" else "w2mc4", K)] = (
                lambda d, n_rows, pairs, stream, f=fn:
                f(d, self.vq_tab, n_rows, pairs, stream))
        vqs = [fn for (t, _K), fn in pf.items() if t == "vqs"]
        self.kind += (f", prefill {'smem' if vqs else 'vqmc8'} "
                      f"(parity {max(worst.values()):.1e})")
        return (32, vqs[0].rows, vqs[0].mt) if vqs else (32, None, None)

    def prefill_start(self, i: int, x, topk_ids, topk_weights):
        """RG1208b: this device's experts of layer i for an eager call of
        any size, on a side stream (fixed warm set only). The inputs cross
        on the main GPU's stream (no P2P needed); returns y [T, H] f32 on
        this device, for prefill_join."""
        from vllm.utils import torch_utils
        tls = torch_utils._current_stream_tls
        prev = getattr(tls, "value", None)
        if not hasattr(self, "pstream"):
            self.pstream = torch.cuda.Stream(device=self.dev)
        try:
            with torch.cuda.device(self.dev), torch.cuda.stream(self.pstream):
                xh = x.to(self.dev, non_blocking=True)
                ids = topk_ids.to(self.dev, non_blocking=True)
                w = topk_weights.to(self.dev, non_blocking=True).float()
                nl = self.nrows[i]
                loc = self.hmap[i][ids.clamp(0, self.E).long()]
                w = torch.where(loc < nl, w, 0.0)
                return self._forward(xh, w, loc, self.planes[i], nl,
                                     self.noslots[i],
                                     mb=self.pf[0] if self.pf else 4)
        finally:
            tls.value = prev

    def prefill_join(self, y, dev):
        """y back to the main GPU, ordered after the side stream."""
        from vllm.utils import torch_utils
        tls = torch_utils._current_stream_tls
        prev = getattr(tls, "value", None)
        try:
            with torch.cuda.device(self.dev), torch.cuda.stream(self.pstream):
                return y.to(dev, non_blocking=True)
        finally:
            tls.value = prev

    def _forward(self, x, w, ids, rows, E, noslot, rowmap=None, nrow=None,
                 out=None, li=0, mb=4):
        """Decode moe_w2 over slot-layout rows [E * slot_bytes]; routes with
        ids == E (not this engine's) are skipped. rowmap ([E + 1] i32, E ->
        nrow): rows are pool rows [nrow * slot_bytes], looked up per block.
        out (fused combine): y goes to out[li] (P2P), returns None."""
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size)
        cb, H, I = self.cubit, self.H, self.I
        # routes per token = the ids' width: kcap from the decode blocks,
        # the model's top-k from prefill_start (RG1208b: kcap there mixed up
        # every token index)
        T, kc = ids.shape
        assert x.shape[0] == T and w.shape == ids.shape
        sorted_ids, expert_blocks, num_post = moe_align_block_size(
            ids, mb, E + 1)
        slots = sorted_ids.numel()
        pairs = slots // mb
        dev = x.device
        valid = sorted_ids < T * kc
        if (_FRONT and cb._QUANT_GATHER and cb._triton_e4m3()
                and cb._G1 == 32 and cb._A32_DIRECT):
            # HF1207h: quantize each slot's token row straight into a1/as1
            # (the main path's _quant_gather_kernel; filler slots -> 0)
            from vllm.model_executor.layers.quantization.utils.fp8_utils \
                import get_fp8_min_max
            a1 = torch.empty((slots, H), dtype=torch.float8_e4m3fn,
                             device=dev)
            as1 = torch.empty((slots, H // 32), dtype=torch.float32,
                              device=dev)
            cb._quant_gather_kernel[(slots,)](
                sorted_ids, x, a1, as1, T * kc, kc, H, x.stride(0), 1e-10,
                get_fp8_min_max()[1], GROUPS=32, UE8M0=cb._A32_UE8M0,
                num_warps=4)
        else:
            xq = torch.zeros((T + 1, H), dtype=torch.float8_e4m3fn,
                             device=dev)
            xs = torch.zeros((T + 1, H // 32), dtype=torch.float32,
                             device=dev)
            cb._quant_a32(x, xq[:T], xs[:T], cb._G1)
            r = torch.where(valid, sorted_ids // kc,
                            torch.full_like(sorted_ids, T))
            a1 = xq.index_select(0, r)
            as1 = xs.index_select(0, r)
        c13 = torch.empty((slots, 2 * I), dtype=torch.bfloat16, device=dev)
        act = torch.empty((slots, I), dtype=torch.bfloat16, device=dev)
        a2 = torch.empty((slots, I), dtype=torch.float8_e4m3fn, device=dev)
        as2 = torch.empty((slots, I // 32), dtype=torch.float32, device=dev)
        c2 = torch.empty((slots, H), dtype=torch.bfloat16, device=dev)
        d = torch.empty((4, pairs, 6), dtype=torch.int64, device=dev)
        b = rows.data_ptr()
        sb = self.slot_bytes
        o = self.offs
        n_rows = E + 1
        if rowmap is not None:
            expert_blocks = rowmap[expert_blocks.clamp(0, E).long()]
            n_rows = nrow + 1
        cb._desc_build_kernel[(triton.cdiv(pairs, 256),)](
            expert_blocks, num_post, noslot, d,
            a1.data_ptr(), as1.data_ptr(), c13.data_ptr(),
            a2.data_ptr(), as2.data_ptr(), c2.data_ptr(),
            b + o[0], b + o[1], b + o[2], b + o[3], a1.data_ptr(),
            sb, sb, sb, sb, 0, 0,
            H, (H // 32) * 4, 4 * I, I, (I // 32) * 4, 2 * H,
            n_rows, pairs, pairs * 6, mb, BLOCK=256)
        tier = self.tier
        if mb > 4:
            # prefill pairs (mb rows): the smem kernel over merged pairs
            # when its row tile divides both halves, else vqmc8
            _mb, srows, smt = self.pf
            if srows and (2 * I) % srows == 0 and H % srows == 0:
                cb._vqs_merge(d[0:2], expert_blocks, valid, pairs, mb,
                              smt // mb)
                tier = "w2vqs"
            else:
                tier = "w2mc4"
        self.fns[(tier, H)](d[0], 2 * I, pairs, None)
        if self.limit is None:
            torch.ops._C.silu_and_mul(act, c13)
        elif cb._SWIGLU_CLAMP_FP32:
            cb._silu_and_mul_clamp_fp32(act, c13, self.limit)
        else:
            torch.ops._C.silu_and_mul_with_clamp(act, c13, self.limit, 1.0,
                                                 0.0)
        cb._quant_a32(act, a2, as2, cb._G2)
        self.fns[(tier, I)](d[1], H, pairs, None)
        if _FUSED:
            n = T * kc
            inv = torch.full((n,), -1, dtype=torch.int32, device=dev)
            _inv_kernel[(triton.cdiv(slots, 256),)](sorted_ids, inv, slots,
                                                     n, BLOCK=256)
            y = (None if out is not None else
                 torch.empty((T, H), dtype=torch.float32, device=dev))
            _combine_kernel[(T, triton.cdiv(H, 1024))](
                c2, inv, w.reshape(-1), ids.reshape(-1),
                out[li].data_ptr() if y is None else y.data_ptr(), H, E,
                KC=kc, BLOCK=1024, PEER=y is None, num_warps=4)
            return y
        route = sorted_ids.clamp(max=T * kc - 1)
        ws = w.reshape(-1)[route]
        # dummy-expert rows were never computed (garbage): drop them by
        # destination, not by weight
        valid = valid & (ids.reshape(-1)[route] != E)
        ws = torch.where(valid, ws, torch.zeros_like(ws))
        dst = torch.where(valid, sorted_ids,
                          torch.full_like(sorted_ids, T * kc)).long()
        gath = torch.zeros((T * kc + 1, H), dtype=torch.float32, device=dev)
        gath.index_copy_(0, dst, c2.float() * ws.unsqueeze(1))
        return gath[:T * kc].view(T, kc, H).sum(dim=1)
