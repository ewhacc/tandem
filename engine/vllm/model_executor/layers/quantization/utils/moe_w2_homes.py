# SPDX-License-Identifier: Apache-2.0
"""Full FP4 without a full copy of the experts in RAM (VLLM_MOE_W2_HOMES=1).

Every expert has one fixed home: the main GPU's pool, one helper card
(ROCm daemon), or RAM. The package ranking decides: hottest on the main GPU,
next on the helper cards, coldest in RAM. The loader puts main homes straight
into pool slots that are never evicted, skips the helpers' experts (the
daemons read the checkpoint themselves) and keeps rows only for RAM homes.

Prompts still copy RAM homes into the main pool (the main GPU computes what
the helpers do not hold), so with RAM homes the pool keeps spare slots for
two layers' worth of them (this layer + the next one's prefetch).

A route always has a server: resident on the main GPU, held by a helper, or
in RAM on the CPU. An access to a row that is not in RAM is a bug and stops
the process (rows_for raises; the address range is PROT_NONE for the CPU
engine), it never reads zeros."""
from __future__ import annotations

import ctypes
import mmap
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MAIN, HELPER, RAM = 0, 1, 2
_PAGE = mmap.PAGESIZE
_PLAN = None


def enabled() -> bool:
    return os.getenv("VLLM_MOE_W2_HOMES", "0") == "1"


class Plan:
    def __init__(self, home: torch.Tensor, keys: list, n_main: int,
                 spare: int):
        self.home, self.keys = home, keys     # [layers, E] u8, layer keys
        self.idx = {k: i for i, k in enumerate(keys)}
        self.n_main, self.spare = n_main, spare

    def of(self, layer_key: int) -> torch.Tensor:
        if layer_key not in self.idx:
            raise RuntimeError(f"moe_w2 homes: layer {layer_key} is not in "
                               "the package ranking")
        return self.home[self.idx[layer_key]]

    def count(self, what: int) -> int:
        return int((self.home == what).sum())


def make_plan(order: list, keys: list, n_experts: int, n_slots: int,
              n_helper: int, copies: int = 0) -> Plan:
    """order: [(layer key, expert)] hottest first, every expert once.
    copies: main slots kept free of homes (moe_w2_copies)."""
    total = len(keys) * n_experts
    if len(order) != total or len(set(order)) != total:
        raise RuntimeError(f"moe_w2 homes: the ranking lists {len(order)} of "
                           f"{total} experts")
    idx = {k: i for i, k in enumerate(keys)}
    spare = copies
    while True:
        n_main = min(n_slots - spare, total)
        if n_main < len(keys):
            raise RuntimeError(
                f"moe_w2 homes: {n_slots} main slots cannot hold {spare} "
                "spare slots for the RAM experts of a prompt; add helper "
                "memory or raise BASE_GB")
        home = torch.full((len(keys), n_experts), RAM, dtype=torch.uint8)
        for r, (li, ei) in enumerate(order[:n_main + n_helper]):
            home[idx[li], ei] = MAIN if r < n_main else HELPER
        ram = int((home == RAM).sum(1).max())
        need = 2 * ram + 8 if ram else 0
        if need <= spare:
            return Plan(home, list(keys), n_main, spare)
        spare = need


def plan(n_experts: int, slot_bytes: int, n_slots: int) -> Plan:
    """The process's plan (built once, from the ranking and the env sizes)."""
    global _PLAN
    if _PLAN is not None:
        return _PLAN
    from vllm.model_executor.layers.quantization.utils import (
        moe_w2_copies, moe_w2_cpu, moe_w2_cubit, moe_w2_ep, moe_w2_helper)
    bad = []
    if not moe_w2_cubit.fp4_full():
        bad.append("full FP4")
    if not moe_w2_helper.rocm() or not moe_w2_helper.devices():
        bad.append("ROCm helper cards (HELPER_AMD)")
    if (moe_w2_helper.split_mode() or os.getenv("VLLM_MOE_W2_HELPER_DYN", "0")
            == "1" or os.getenv("VLLM_MOE_W2_HELPER_OFF", "").strip()
            or os.getenv("VLLM_MOE_W2_HELPER_FAKE", "").strip()):
        bad.append("the plain slice split (no HELPER_DYN / OFF / FAKE)")
    if moe_w2_ep.tp_ids()[0] > 1:
        bad.append("one main GPU")
    if not moe_w2_cpu._HPF:
        bad.append("VLLM_MOE_W2_HELPER_PF=1")
    if moe_w2_cpu._HMIN != 1:
        bad.append("VLLM_MOE_W2_HELPER_MIN_T=1")
    if moe_w2_cubit._PREFILL_T != moe_w2_cpu._TCAP:
        bad.append(f"VLLM_MOE_W2_PREFILL_T={moe_w2_cpu._TCAP} (STEP_T)")
    # it loads rows of predicted experts, which may not be in RAM here
    if os.getenv("VLLM_MOE_W2_CPU_PF", "0") != "0":
        bad.append("VLLM_MOE_W2_CPU_PF=0")
    if os.getenv("VLLM_MOE_W2_PREFILL_LEND", "off") not in ("", "off", "0"):
        bad.append("LEND=off")
    if bad:
        raise RuntimeError("VLLM_MOE_W2_HOMES=1 needs: " + "; ".join(bad))
    path = os.getenv("VLLM_MOE_W2_BASE_RAM_RANK", "")
    if not path or not os.path.exists(path):
        raise RuntimeError("VLLM_MOE_W2_HOMES=1 needs the package ranking")
    with open(path) as f:
        keys = sorted({int(ln.split()[0]) for ln in f
                       if ln.strip() and not ln.startswith("#")})
    order = [(li, ei) for _c, li, ei
             in moe_w2_helper._rank_entries(keys, n_experts)]
    n_helper = int(moe_w2_helper.warm_gb() * moe_w2_helper.scale() * 2**30
                   // slot_bytes)          # = moe_w2_helper.warm_sets
    p = make_plan(order, keys, n_experts, n_slots, n_helper,
                  moe_w2_copies.count())
    ram = p.count(RAM) * slot_bytes
    with open("/proc/meminfo") as f:
        avail = next(int(ln.split()[1]) * 1024 for ln in f
                     if ln.startswith("MemAvailable"))
    logger.info(
        "moe_w2 homes: no full RAM copy. %d experts: %d on the main GPU (+%d "
        "slots for prompts and copies), %d on the helper cards, %d in RAM "
        "(%.1f GiB; %.1f GiB available now)", len(order), p.count(MAIN),
        p.spare, p.count(HELPER), p.count(RAM), ram / 2**30, avail / 2**30)
    if ram > avail * 0.95:
        raise RuntimeError(
            f"moe_w2 homes: {ram / 2**30:.1f} GiB of experts have no GPU home "
            f"and only {avail / 2**30:.1f} GiB of RAM is available; add "
            "helper cards / HELPER_GB, raise BASE_GB, or add RAM")
    _PLAN = p
    return p


def _libc():
    c = ctypes.CDLL(None, use_errno=True)
    c.mmap.restype = ctypes.c_void_p
    c.mmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                       ctypes.c_int, ctypes.c_int, ctypes.c_long)
    for fn in (c.mprotect, c.madvise):
        fn.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    c.munmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    return c


def runs(ids: list) -> list:
    """Ascending ids -> [(first, count)] of consecutive ids."""
    out = []
    for e in ids:
        if out and out[-1][0] + out[-1][1] == e:
            out[-1][1] += 1
        else:
            out.append([e, 1])
    return [tuple(r) for r in out]


class SparseRows:
    """[E, row_bytes] address range with memory only behind some rows, so
    every reader keeps addressing expert e at row e."""

    def __init__(self, n_experts: int, row_bytes: int, ids: list,
                 pin: bool = True):
        self.c = _libc()
        self.size = -(-n_experts * row_bytes // _PAGE) * _PAGE
        MAP_NORESERVE = 0x4000
        p = self.c.mmap(None, self.size, 0, mmap.MAP_PRIVATE
                        | mmap.MAP_ANONYMOUS | MAP_NORESERVE, -1, 0)
        if p is None or p == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "mmap of the expert range")
        self.ptr, self.reg = p, []
        for e, n in runs(sorted(ids)):
            a = p + e * row_bytes // _PAGE * _PAGE
            b = p + -(-(e + n) * row_bytes // _PAGE) * _PAGE
            if self.c.mprotect(a, b - a, mmap.PROT_READ | mmap.PROT_WRITE):
                raise OSError(ctypes.get_errno(), "mprotect of expert rows")
            self.c.madvise(a, b - a, 14)            # MADV_HUGEPAGE, optional
            if pin:
                rc = torch.cuda.cudart().cudaHostRegister(
                    a, b - a, 3)
                if int(rc) != 0:
                    raise RuntimeError(f"cudaHostRegister({b - a} B): {rc}")
                self.reg.append(a)
        buf = (ctypes.c_uint8 * (n_experts * row_bytes)).from_address(p)
        self.tensor = torch.frombuffer(buf, dtype=torch.uint8).view(
            n_experts, row_bytes)

    def release(self) -> None:
        for a in self.reg:
            torch.cuda.cudart().cudaHostUnregister(a)
        self.reg = []
        if self.ptr:
            self.tensor = None
            self.c.munmap(self.ptr, self.size)
            self.ptr = 0


class HomesStore:
    """FP4 tier store: rows of the RAM homes only, at row = expert id."""

    resident = True

    def __init__(self, slot_bytes: int, pinned: bool = True):
        self.slot_bytes, self._pinned = slot_bytes, pinned
        self._layers: dict = {}
        self._has: dict = {}          # layer key -> [E] bool: in RAM
        self._bufs: list = []

    def __contains__(self, layer_key: int) -> bool:
        return layer_key in self._layers

    def __len__(self) -> int:
        return len(self._layers)

    def open_layer(self, layer_key: int, has: torch.Tensor) -> torch.Tensor:
        """Reserve the layer; the caller fills the rows where `has`."""
        buf = SparseRows(int(has.numel()), self.slot_bytes,
                         has.nonzero().flatten().tolist(), self._pinned)
        self._bufs.append(buf)
        self._has[layer_key] = has.clone()
        return buf.tensor

    def add_open_layer(self, layer_key: int, rows: torch.Tensor) -> None:
        self._layers[layer_key] = rows

    def has(self, layer_key: int) -> torch.Tensor:
        return self._has[layer_key]

    def rows_for(self, pairs, scan: bool = False) -> list:
        for li, ei in pairs:
            if not bool(self._has[li][ei]):
                raise RuntimeError(f"moe_w2 homes: layer {li} expert {ei} was "
                                   "requested from RAM but its home is a GPU")
        return [self._layers[li][ei] for li, ei in pairs]

    def release(self) -> None:
        self._layers, self._has = {}, {}
        for b in self._bufs:
            b.release()
        self._bufs = []
