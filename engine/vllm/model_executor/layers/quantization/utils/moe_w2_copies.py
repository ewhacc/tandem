# SPDX-License-Identifier: Apache-2.0
"""Temporary copies of busy experts on the main GPU (VLLM_MOE_W2_HOT_COPIES=N,
with VLLM_MOE_W2_HOMES=1).

Every expert keeps its fixed home (moe_w2_homes). N main pool slots hold no
home; they follow the traffic: an expert whose home is a helper card or RAM
gets a copy there while it is busy. Dropping a copy loses nothing, the
expert's routes go back to its home.

  note()   manager thread, tier lock held: decayed route counts, picks the
           experts worth a copy
  _run()   own thread: reads the row (helper: the daemon writes it to a
           shared block; RAM: the pinned row), packs it to the pool layout
           in a GPU stage buffer
  HOME_SWAPS=R (per second): an expert on a helper card that stays busier
  than a main home of its layer changes places with it. Order (the expert
  that leaves the main GPU is A, the one that comes is B, on the card's row r):
    0 B gets a copy; it becomes a fixed slot
    1 every step that could still send B to the card has finished
    2 the daemon unmaps B, takes A's row into r, maps A
    3 step boundary: owner tables flip; A's slot is an ordinary copy slot
  Both are on the main GPU from 0 to 3, so every route always has a server.

  flush()  runner thread at a step boundary: picks the slot, unmaps the old
           copy on the forward stream, then copies and maps on the copy
           stream (same order as the tier's own fills)."""
from __future__ import annotations

import math
import os
import queue
import threading
import time

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_TAU = float(os.getenv("VLLM_MOE_W2_HOT_COPIES_TAU", "5"))     # seconds
_HYST, _MIN = 1.25, 4.0
_SWAP_TAU, _SWAP_HYST, _SWAPS_MAX = float(os.getenv(
    "VLLM_MOE_W2_HOME_SWAPS_TAU", "20")), 1.5, 8
_STAGE = 8          # rows on their way to the pool
_AUDIT = os.getenv("VLLM_MOE_W2_HOMES_AUDIT", "0") == "1"
# or a path: once that file exists, compare every home on the GPUs with the
# checkpoint, write the result into it (run it on an idle server)
_SWEEP = os.getenv("VLLM_MOE_W2_HOMES_AUDIT", "0")
_SWEEP = _SWEEP if "/" in _SWEEP else ""
_PERIOD = 0.05      # seconds between plans
# measurement only, a path: while that file says "swaps" no new swap starts,
# while it says "all" no new copy either (what they cost at equal placement)
_HOLD = os.getenv("VLLM_MOE_W2_COPIES_HOLD", "")


def _held() -> str:
    try:
        with open(_HOLD) as f:
            return f.read().strip()
    except OSError:
        return ""


def count() -> int:
    return int(os.getenv("VLLM_MOE_W2_HOT_COPIES", "0"))


def swap_rate() -> float:
    return float(os.getenv("VLLM_MOE_W2_HOME_SWAPS", "0"))


def miss_target() -> float:
    """Swaps pause while a smaller share of the routes than this misses the
    main GPU: helpers with time to spare should keep some of the busy
    experts, or the main GPU becomes the limit. 0 = never pause."""
    return float(os.getenv("VLLM_MOE_W2_HOME_SWAPS_MISS", "0"))


def choose_swaps(F: torch.Tensor, main: torch.Tensor, helper: torch.Tensor,
                 n: int) -> list:
    """[(layer row, A, B)]: per layer the least busy main home A against the
    busiest helper home B; the n largest gains."""
    if n <= 0:
        return []
    fb, b = torch.where(helper, F, torch.full_like(F, -1.0)).max(1)
    fa, a = torch.where(main, F, torch.full_like(F, math.inf)).min(1)
    ok = fb > fa * _SWAP_HYST + _MIN
    rows = ok.nonzero().flatten()
    rows = rows[torch.argsort(fb[rows] - fa[rows], descending=True)[:n]]
    return [(int(r), int(a[r]), int(b[r])) for r in rows]


def choose(F: torch.Tensor, cand: torch.Tensor, held: torch.Tensor,
           n_free: int, cap: int) -> list:
    """Experts (flat ids) worth a copy, busiest first. F [n] counts, cand [n]
    bool, held: counts of the present copies (any order)."""
    k = min(cap, int(cand.sum()))
    if k <= 0:
        return []
    f = torch.where(cand, F, torch.full_like(F, -1.0))
    top = torch.topk(f, k)
    low = torch.sort(held).values[:k].tolist()
    out = []
    for v, e in zip(top.values.tolist(), top.indices.tolist()):
        if len(out) < n_free:
            bar = 0.0
        elif len(out) - n_free < len(low):
            bar = low[len(out) - n_free] * _HYST
        else:
            break
        if v <= bar + _MIN:
            break
        out.append(e)
    return out


class Copies:
    def __init__(self, tier, keys, home, cards, procs, rb, dims, wb=None,
                 own=None, own_dev=None, keep=None):
        """home: moe_w2_homes.Plan; cards: per card a list (per layer) of its
        expert ids; rb: shared block [cards, slot_bytes]; dims: (N13, K13,
        N2, K2). Swaps: wb: shared block like rb (engine -> card); own /
        own_dev: the owner tables [layers, E] (host / GPU); keep: per layer
        the expert that must stay on the main GPU (the dropped routes'
        fallback)."""
        from vllm.model_executor.layers.quantization.utils import moe_w2_homes
        self.t, self.home, self.procs, self.rb = tier, home, procs, rb
        self.dims, self.dev = dims, tier.dev
        self.layer = {k: i for i, k in enumerate(keys)}
        self.card = {(keys[i], e): g for g, p in enumerate(cards)
                     for i, ids in enumerate(p) for e in ids}
        self.alt = {(keys[i], g): p[i][0] for g, p in enumerate(cards)
                    for i in range(len(keys)) if p[i]}
        # normal tensors: the manager thread updates F in place
        with torch.inference_mode(False):
            self.known = torch.zeros(tier._mirror.shape, dtype=torch.bool)
            for k in keys:
                self.known[k] = True
            self.F = torch.zeros(tier._mirror.shape, dtype=torch.float32)
            self.F2 = torch.zeros((len(keys), self.F.shape[1]),
                                  dtype=torch.float32)
            self.row_of = torch.full((self.F.shape[0],), -1, dtype=torch.long)
            for i, k in enumerate(keys):
                self.row_of[k] = i
            self.kidx = torch.tensor(keys, dtype=torch.long)
            # homes that may move, in table order (layers, E)
            self.m_main = home.home == moe_w2_homes.MAIN
            self.m_help = home.home == moe_w2_homes.HELPER
            if keep is not None:
                self.m_main[torch.arange(len(keys)), keep.cpu().long()] = False
        self.keys, self.wb, self.own, self.own_dev = keys, wb, own, own_dev
        self.rate = swap_rate() if wb is not None else 0.0
        self.credit, self.n_swap, self.n_cancel = 0.0, 0, 0
        self.target = miss_target()
        self.r_all = self.r_miss = 0.0      # recent routes (_TAU): all, missed
        self.n_audit = 0
        self._abuf = None
        self.sw: dict = {}      # (layer key, B) -> [A, state, event]
        self.t_dec = self.t_plan = self.t_log = time.monotonic()
        self.stage = torch.empty((_STAGE, tier.slot_bytes), dtype=torch.uint8,
                                 device=self.dev)
        self.free = list(range(_STAGE))
        self.stream = torch.cuda.Stream(device=self.dev)
        self.want: queue.Queue = queue.Queue()
        self.ready: list = []       # (li, ei, stage row)
        self.moving: list = []      # (event, stage rows)
        self.flight: set = set()    # experts between note() and flush()
        self.n = self.n_late = self.n_log = 0
        self.t_read = 0.0
        self.err = None
        for g in range(len(procs)):
            self._check(cards[g], keys, g)
        threading.Thread(target=self._run, daemon=True,
                         name="tandem-copies").start()

    # -------------------------------------------------------------- rows
    def _row(self, li: int, ei: int, out: torch.Tensor) -> None:
        """(li, ei) in the pool layout -> out (GPU), done on return."""
        from vllm.model_executor.layers.quantization.utils import (
            moe_w2_cubit, moe_w2_homes)
        if int(self.home.of(li)[ei]) == moe_w2_homes.RAM:
            with torch.cuda.stream(self.stream):
                out.copy_(self.t._store.rows_for([(li, ei)])[0],
                          non_blocking=True)
            self.stream.synchronize()
            return
        g = self.card.get((li, ei))
        if g is None:       # HELPER_SCALE (speed only): any row of the layer
            g = ei % len(self.procs)
            ei = self.alt[(li, g)]
        r = self.procs[g].request({"read": [self.layer[li], ei]})
        if not r.get("ok"):
            raise RuntimeError(f"helper card {g}: read of layer {li} expert "
                               f"{ei} failed: {r}")
        N13, K13, N2, K2 = self.dims
        with torch.cuda.stream(self.stream):
            b = self.rb[g].to(self.dev, non_blocking=True)
            w13, s13, w2, s2 = b.split([N13 * K13 // 2, N13 * K13 // 32,
                                        N2 * K2 // 2, N2 * K2 // 32])
            out.copy_(moe_w2_cubit.pack_mxfp4_row(
                w13.view(N13, K13 // 2), s13.view(N13, K13 // 32),
                w2.view(N2, K2 // 2), s2.view(N2, K2 // 32)))
        self.stream.synchronize()

    def _check(self, sets, keys, g: int) -> None:
        """One expert per card: what the card sends back must be the
        checkpoint's row, byte for byte."""
        from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
        i = next(i for i, s in enumerate(sets) if s)
        self._row(keys[i], sets[i][-1], self.stage[0])
        want = moe_w2_cubit.ckpt_row(
            moe_w2_cubit.FP4_FULL_LIDX[keys[i]], sets[i][-1], self.dev)
        if not torch.equal(want, self.stage[0]):
            raise RuntimeError(f"moe_w2 copies: helper card {g} sent back a "
                               "row that differs from the checkpoint")
        if self.wb is not None:
            # and it must keep what the engine sends
            e = sets[i][-1]
            self._send(i, g, e, e, self.stage[0])
            self.stage[0].zero_()
            self._row(keys[i], e, self.stage[0])
            if not torch.equal(want, self.stage[0]):
                raise RuntimeError(f"moe_w2 copies: helper card {g}: a row "
                                   "written to it came back different")

    def _send(self, i: int, g: int, b: int, a: int, row: torch.Tensor) -> None:
        """Card g: expert a (pool row on the main GPU) takes b's place in
        layer i (a = -1: transfer only, HELPER_SCALE)."""
        from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
        with torch.cuda.stream(self.stream):
            self.wb[g].copy_(moe_w2_cubit.unpack_mxfp4_row(row, *self.dims),
                             non_blocking=True)
        self.stream.synchronize()
        r = self.procs[g].request({"put": [i, b, a]})
        if not r.get("ok"):
            raise RuntimeError(f"helper card {g}: write to layer row {i} "
                               f"failed: {r}")

    # -------------------------------------------------------------- plan
    def _open(self) -> torch.Tensor:
        """[n_slots] bool: slots that hold no home."""
        return ~self.t._home

    def note(self, li: torch.Tensor, ei: torch.Tensor,
             cnt: torch.Tensor) -> None:
        now = time.monotonic()
        self.F *= math.exp(-(now - self.t_dec) / _TAU)
        if self.rate > 0:
            self.F2 *= math.exp(-(now - self.t_dec) / _SWAP_TAU)
            r = self.row_of[li]
            self.F2[r[r >= 0], ei[r >= 0]] += cnt.float()[r >= 0]
        d = math.exp(-(now - self.t_dec) / _TAU)
        c = cnt.float()
        self.r_all = self.r_all * d + float(c.sum())
        self.r_miss = self.r_miss * d + float(
            c[self.t._mirror[li, ei] < 0].sum())
        self.t_dec = now
        self.F[li, ei] += c
        if now - self.t_plan < _PERIOD:
            return
        self.t_plan, dt = now, now - self.t_plan
        if self.err is not None:
            return
        hold = _held() if _HOLD else ""
        if hold == "all":
            return
        room = _STAGE - len(self.flight)
        if room <= 0:
            return
        t = self.t
        E = self.F.shape[1]
        cand = ((t._mirror < 0) & self.known).view(-1)
        for a, b in self.flight:
            cand[a * E + b] = False
        o = self._open() & (t._owner_li >= 0)
        held = self.F[t._owner_li[o], t._owner_ei[o]]
        for e in choose(self.F.view(-1), cand, held, len(t._free), room):
            p = (e // E, e % E)
            self.flight.add(p)
            self.want.put(p)
        if self.rate > 0 and not hold:
            self._plan_swaps(dt)

    def _plan_swaps(self, dt: float) -> None:
        if self.r_miss < self.target * self.r_all:
            return
        self.credit = min(self.credit + self.rate * dt, _SWAPS_MAX)
        n = min(int(self.credit), _SWAPS_MAX - len(self.sw))
        if n <= 0:
            return
        main, helper = self.m_main, self.m_help
        if self.sw:
            busy = [self.row_of[k].item() for k, _b in self.sw]
            main = main.clone()
            main[busy] = False      # one swap per layer at a time
        for i, a, b in choose_swaps(self.F2, main, helper, n):
            p = (self.keys[i], b)
            if int(self.t._mirror[p]) < 0 and p not in self.flight:
                if len(self.flight) >= _STAGE:
                    break
                self.flight.add(p)
                self.want.put(p)
            self.sw[p] = [a, 0, None]
            self.credit -= 1

    def _swap_step(self) -> None:
        """Runner thread, step boundary: move every swap one state on."""
        t = self.t
        flip, fence = [], None
        with t._lock:
            busy = t._busy_mask()
            for p, s in list(self.sw.items()):
                if s[1] == 0:
                    slot = int(t._mirror[p])
                    if slot < 0:
                        if p not in self.flight:    # lost its copy
                            del self.sw[p]
                            self.n_cancel += 1
                    elif not busy[slot]:
                        t._home[slot] = True
                        if fence is None:
                            fence = torch.cuda.Event()
                            fence.record()
                        s[1], s[2] = 1, fence
                elif s[1] == 1 and s[2].query():
                    s[1] = 2
                    self.want.put((*p, s))
                elif s[1] == 3:
                    flip.append((p, s[0]))
                    del self.sw[p]
            if not flip:
                return
            from vllm.model_executor.layers.quantization.utils import (
                moe_w2_homes)
            ii, ee, vv = [], [], []
            for (k, b), a in flip:
                i = int(self.row_of[k])
                v = int(self.own[i, b])
                self.own[i, a], self.own[i, b] = v, 0
                ii += [i, i]
                ee += [a, b]
                vv += [v, 0]
                self.home.home[i, a] = moe_w2_homes.HELPER
                self.home.home[i, b] = moe_w2_homes.MAIN
                self.m_main[i, a], self.m_main[i, b] = False, True
                self.m_help[i, a], self.m_help[i, b] = True, False
                if t._pf_held is not None:
                    t._pf_held[k, a], t._pf_held[k, b] = True, False
                if t._sole is not None:
                    t._sole[k, a], t._sole[k, b] = False, True
                t._home[int(t._mirror[k, a])] = False
            E = self.own.shape[1]
            idx = torch.tensor([x * E + y for x, y in zip(ii, ee)])
            val = torch.tensor(vv, dtype=self.own_dev.dtype)
            self.own_dev.view(-1).index_copy_(
                0, idx.pin_memory().to(self.dev, non_blocking=True),
                val.pin_memory().to(self.dev, non_blocking=True))
            self.n_swap += len(flip)

    def _do_swap(self, k: int, b: int, s: list) -> None:
        i, a = self.layer[k], s[0]
        g = self.card.get((k, b))
        slot = int(self.t._mirror[k, a])
        if g is None:       # HELPER_SCALE: the traffic only
            g = b % len(self.procs)
            self._send(i, g, self.alt[(k, g)], -1, self.t.pool[slot])
        else:
            self._send(i, g, b, a, self.t.pool[slot])
            del self.card[(k, b)]
            self.card[(k, a)] = g
            if self.alt.get((k, g)) == b:
                self.alt[(k, g)] = a
            if _AUDIT:
                self._audit(k, a, b)
        s[1] = 3

    def _audit(self, k: int, a: int, b: int) -> None:
        """Test (VLLM_MOE_W2_HOMES_AUDIT=1): after every swap both experts
        must equal the checkpoint at their new homes."""
        from vllm.model_executor.layers.quantization.utils import (
            moe_w2_cubit, moe_w2_homes)
        # Reference and comparison on the CPU: a buffer allocated on the
        # forward stream can be a block that queued prompt work still writes
        lidx = moe_w2_cubit.FP4_FULL_LIDX[k]
        if self._abuf is None:
            with torch.cuda.stream(self.stream):
                self._abuf = torch.empty_like(self.stage[0])

        def host(x):
            with torch.cuda.stream(self.stream):
                return x.cpu()

        def bad(x, e):
            return int((x != moe_w2_cubit.ckpt_row(lidx, e, "cpu")).sum())

        self._row(k, a, self._abuf)
        card = host(self._abuf)
        n = bad(card, a)
        if n:
            src = int(self.t._mirror[k, a])
            m = host(self.t.pool[src]) if src >= 0 else None
            raise RuntimeError(
                f"AUDIT layer {k}: expert {a} on the helper card differs from "
                f"the checkpoint in {n} bytes; its main row (slot {src}) in "
                f"{bad(m, a) if m is not None else -1}, card = main: "
                f"{m is not None and torch.equal(m, card)}")
        slot = int(self.t._mirror[k, b])
        n = bad(host(self.t.pool[slot]), b) if slot >= 0 else -1
        if n:
            raise RuntimeError(f"AUDIT layer {k}: expert {b} on the main GPU "
                               f"(slot {slot}) differs from the checkpoint in "
                               f"{n} bytes")
        self.n_audit += 1
        if self.n_audit in (1, 10, 100, 1000) or self.n_audit % 5000 == 0:
            logger.info("moe_w2 copies AUDIT: %d swaps checked, all equal "
                        "to the checkpoint", self.n_audit)

    def _sweep(self) -> str:
        """Test: every home on the main GPU and on the cards against the
        checkpoint, byte for byte, on the CPU."""
        from concurrent.futures import ThreadPoolExecutor
        from vllm.model_executor.layers.quantization.utils import moe_w2_cubit
        with self.t._lock:
            main = [(self.keys[i], e, int(self.t._mirror[self.keys[i], e]))
                    for i, e in self.home_ids("main")]
        card = sorted(self.card)
        with torch.cuda.stream(self.stream):
            buf = torch.empty_like(self.stage[0])

        def bad(k, e, x):
            return int((x != moe_w2_cubit.ckpt_row(
                moe_w2_cubit.FP4_FULL_LIDX[k], e, "cpu")).sum())

        out = {"main": [], "card": []}
        with ThreadPoolExecutor(8) as ex:
            for kind, jobs in (("main", main), ("card", card)):
                for a in range(0, len(jobs), 64):
                    fs = []
                    for j in jobs[a:a + 64]:
                        if kind == "main":
                            if j[2] < 0:
                                out[kind].append((*j[:2], -1))
                                continue
                            src = self.t.pool[j[2]]
                        else:
                            self._row(*j, buf)
                            src = buf
                        with torch.cuda.stream(self.stream):
                            x = src.cpu()
                        fs.append((j[:2], ex.submit(bad, *j[:2], x)))
                    out[kind] += [(*p, f.result()) for p, f in fs
                                  if f.result()]
        return (f"AUDIT sweep after {self.n_swap} swaps: main "
                f"{len(main)} experts, {len(out['main'])} differ "
                f"{out['main'][:5]}; cards {len(card)} experts, "
                f"{len(out['card'])} differ {out['card'][:5]}")

    def home_ids(self, kind: str) -> list:
        """[(layer row, expert)] homed on the main GPU / a card."""
        from vllm.model_executor.layers.quantization.utils import moe_w2_homes
        v = moe_w2_homes.MAIN if kind == "main" else moe_w2_homes.HELPER
        return (self.home.home == v).nonzero().tolist()

    def _run(self) -> None:
        torch.cuda.set_device(self.dev)
        while True:
            try:
                job = self.want.get(timeout=2 if _SWEEP else None)
            except queue.Empty:
                if (os.path.exists(_SWEEP)
                        and not os.path.getsize(_SWEEP)):
                    with torch.inference_mode():
                        r = self._sweep()
                    with open(_SWEEP, "w") as f:
                        f.write(r + "\n")
                    logger.info("moe_w2 copies %s", r)
                continue
            try:
                if len(job) == 3:
                    with torch.inference_mode():
                        self._do_swap(*job)
                    continue
                li, ei = job
                while not self.free:
                    time.sleep(0.001)
                k = self.free.pop()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    self._row(li, ei, self.stage[k])
                self.t_read += time.perf_counter() - t0
                self.ready.append((li, ei, k))
            except Exception as e:  # noqa: BLE001 - homes still serve all
                self.err = e
                logger.error("moe_w2 copies stopped (every expert is still "
                             "served from its home): %s", e)
                return

    # -------------------------------------------------------------- flush
    def flush(self) -> None:
        while self.moving and self.moving[0][0].query():
            self.free.extend(self.moving.pop(0)[1])
        self._fill()
        if self.sw:
            self._swap_step()
        now = time.monotonic()
        if now - self.t_log >= 30 and self.n + self.n_swap > self.n_log:
            logger.info("moe_w2 copies: %d made (%.1f per s since the last "
                        "line, swaps included), %d too late, read + pack %.1f "
                        "ms each; %d swaps with the helper cards, %d given up; "
                        "recent main miss %.1f%%",
                        self.n, (self.n + self.n_swap - self.n_log)
                        / (now - self.t_log), self.n_late,
                        1e3 * self.t_read / max(self.n + self.n_late, 1),
                        self.n_swap, self.n_cancel,
                        100 * self.r_miss / max(self.r_all, 1.0))
            self.t_log, self.n_log = now, self.n + self.n_swap

    def _fill(self) -> None:
        if not self.ready:
            return
        rows = [self.ready.pop(0) for _ in range(len(self.ready))]
        t = self.t
        with t._lock:
            busy = t._busy_mask()
            o = (self._open() & (t._owner_li >= 0) & ~busy
                 & ~t._step_pin_mask & ~t._layer_pin_mask)
            val = torch.where(o, self.F[t._owner_li.clamp(min=0),
                                        t._owner_ei.clamp(min=0)],
                              torch.full((t.n_slots,), math.inf))
            put, un = [], []
            for li, ei, k in rows:
                self.flight.discard((li, ei))
                f = float(self.F[li, ei])
                if int(t._mirror[li, ei]) >= 0:
                    self.free.append(k)     # a prompt fetched it meanwhile
                    self.n_late += 1
                    continue
                if t._free:
                    s = t._free.pop()
                else:
                    s = int(torch.argmin(val))
                    if not (float(val[s]) < f or ((li, ei) in self.sw
                                                  and float(val[s])
                                                  < math.inf)):
                        self.free.append(k)
                        self.n_late += 1
                        continue
                    a, b = int(t._owner_li[s]), int(t._owner_ei[s])
                    t._mirror[a, b] = -1
                    un.append((a, b))
                val[s] = math.inf
                t._mirror[li, ei] = s
                t._own(s, li, ei)
                t._transient[s] = False
                busy[s] = True
                put.append((li, ei, s, k))
            if not put:
                return
            E = self.F.shape[1]
            tab = t.slot_table.view(-1)
            if un:
                idx = torch.tensor([a * E + b for a, b in un]).pin_memory()
                tab.index_fill_(0, idx.to(self.dev, non_blocking=True), -1)
            ev = torch.cuda.Event()
            ev.record()
            t._stream.wait_event(ev)
            idx = torch.tensor([a * E + b for a, b, _s, _k in put]).pin_memory()
            slots = torch.tensor([s for _a, _b, s, _k in put])
            val32 = slots.to(torch.int32).pin_memory()
            with torch.cuda.stream(t._stream):
                for _a, _b, s, k in put:
                    t.pool[s].copy_(self.stage[k], non_blocking=True)
                tab.index_copy_(0, idx.to(self.dev, non_blocking=True),
                                val32.to(self.dev, non_blocking=True))
                done = torch.cuda.Event()
                done.record(t._stream)
            t._fills_inflight.append((done, slots))
            self.moving.append((done, [k for _a, _b, _s, k in put]))
            t._fire_mutate_hooks()
            self.n += len(put)
