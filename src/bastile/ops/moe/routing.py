"""Routing index builder for MoE experts — a counting sort over expert bins.

Replaces the ``torch.sort`` + ``torch.histc`` + ``torch.cumsum`` +
``inv_perm`` scatter chain in ``transformers.integrations.moe`` with three
small kernels. There are only ``num_experts`` distinct keys (128 for
North-Mini-Code-1.0), so a comparison sort is doing a counting sort's job
tens of thousands of times per step.

Determinism
-----------
The permutation is produced by a deterministic block-local counting sort, not
by atomics. Every element's destination is a pure function of the input, so
``perm`` is bit-reproducible run to run. This matters for the weight-gradient
kernels, where rows inside a group are accumulated together and a shuffled
permutation would change the summation order.

Expert-parallel sentinels
-------------------------
Indices with ``expert_id >= num_experts`` (used by expert parallelism to mark
tokens owned by another rank) are given no sorted position at all: their entry
in ``inv_perm`` is set to ``-1`` and the consuming kernels treat that as a
contribution of exactly zero. This reproduces the upstream semantics without
either of the two full-tensor ``masked_fill_`` passes upstream needs, and
without widening the histogram to an extra bin.

Positions at or beyond ``offsets[-1]`` in ``perm`` / ``row_src`` are left
undefined, exactly as upstream leaves the sentinel tail of its own buffers.

Tile-aligned padded layout (``tile_m`` is not None)
---------------------------------------------------
The fused expert GEMM kernels want every expert group to start on a tile
boundary so that a single (m-tile) block never straddles two experts. Passing
``tile_m`` rounds each group's base offset up to a multiple of ``tile_m``:
group ``e`` occupies ``[padded_base_e, padded_base_e + count_e)`` and the rows
up to the next padded base are *holes*. ``perm`` / ``row_src`` are prefilled
with ``-1`` so holes (and the never-written slots of EP sentinels) are
naturally marked and gather back exact zeros in the consumers.

``offsets_padded`` holds the padded *inclusive* end of every group; the last
group's end is extended to the full allocation ``s_pad`` so that
``F.grouped_mm`` sees the whole buffer — the trailing ghost rows are all-zero
and contribute nothing to any weight gradient.
"""

from dataclasses import dataclass

import cuda.tile as ct
import torch
from torch import Tensor

from ..utils import get_sm_count, next_power_of_2

ConstInt = ct.Constant[int]
PAD_ZERO = ct.PaddingMode.ZERO


@ct.kernel
def _count_kernel(ids, counts, S: ConstInt, NUM_EXPERTS: ConstInt, TILE_S: ConstInt, TILE_E: ConstInt):
    """Per-block histogram of expert ids into `counts` of shape (num_blocks, TILE_E)."""
    bid = ct.bid(0)
    nblocks = ct.num_blocks(0)
    ntiles = ct.cdiv(S, TILE_S)

    row_base = ct.reshape(ct.arange(TILE_S, dtype=ct.int32), (TILE_S, 1))

    # Each block owns a contiguous run of tiles. A strided assignment would make
    # the sort unstable, because block b's later tiles would be placed ahead of
    # block b+1's earlier ones.
    per_block = ct.cdiv(ntiles, nblocks)
    t_start = bid * per_block
    my_row = ct.full((TILE_S, 1), bid, dtype=ct.int32)
    ones = ct.full((TILE_S, 1), 1, dtype=ct.int32)
    neg = ct.full((TILE_S, 1), -1, dtype=ct.int32)

    # Trailing iterations past `ntiles` read padded zeros and are dropped by the
    # `valid` mask, so the loop bound does not need clamping.
    for i in range(per_block):
        t = t_start + i
        raw = ct.load(ids, index=(t,), shape=(TILE_S,), padding_mode=PAD_ZERO)
        e = ct.reshape(ct.astype(raw, ct.int32), (TILE_S, 1))
        rows = ct.add(ct.full((TILE_S, 1), t * TILE_S, dtype=ct.int32), row_base)
        keep = ct.less(rows, ct.full((TILE_S, 1), S, dtype=ct.int32)) & ct.less(
            e, ct.full((TILE_S, 1), NUM_EXPERTS, dtype=ct.int32)
        )
        # Integer atomics are exact and order-independent, so the histogram is
        # deterministic even though the increments race.
        ct.atomic_add(counts, (ct.where(keep, my_row, neg), e), ones, check_bounds=True)


@ct.kernel
def _scan_kernel(counts, block_base, offsets, NBLOCKS: ConstInt, TILE_B: ConstInt, TILE_E: ConstInt):
    """Turn per-block histograms into per-(block, bin) write cursors and group offsets.

    Runs on a single CTA and streams the (NBLOCKS, TILE_E) histogram in row
    tiles, so the launch geometry of the count/scatter kernels is free to use
    the whole GPU without blowing up this tile.
    """
    nrow_tiles = ct.cdiv(NBLOCKS, TILE_B)

    total = ct.zeros((1, TILE_E), dtype=ct.float32)
    for i in range(nrow_tiles):
        c = ct.astype(ct.load(counts, index=(i, 0), shape=(TILE_B, TILE_E), padding_mode=PAD_ZERO), ct.float32)
        total = ct.add(total, ct.sum(c, axis=0, keepdims=True))

    bin_incl = ct.cumsum(total, axis=1)
    running = ct.sub(bin_incl, total)  # exclusive prefix over bins

    for i in range(nrow_tiles):
        c = ct.astype(ct.load(counts, index=(i, 0), shape=(TILE_B, TILE_E), padding_mode=PAD_ZERO), ct.float32)
        block_excl = ct.sub(ct.cumsum(c, axis=0), c)
        ct.store(block_base, index=(i, 0), tile=ct.astype(ct.add(block_excl, running), ct.int32), allow_tma=False)
        running = ct.add(running, ct.sum(c, axis=0, keepdims=True))

    ct.store(offsets, index=(0,), tile=ct.astype(ct.reshape(bin_incl, (TILE_E,)), ct.int32), allow_tma=False)


@ct.kernel
def _scan_padded_kernel(
    counts,
    block_base,
    offsets,
    offsets_padded,
    NBLOCKS: ConstInt,
    TILE_B: ConstInt,
    TILE_E: ConstInt,
    PAD_M: ConstInt,
    S_PAD_UB: ConstInt,
    NUM_EXPERTS: ConstInt,
):
    """Padded variant of ``_scan_kernel``: group bases are rounded up to PAD_M.

    Emits BOTH the real inclusive offsets (same as the unpadded scan) and the
    padded inclusive offsets. Bins at or past ``NUM_EXPERTS - 1`` get a padded
    end of exactly ``S_PAD_UB``: the last real group absorbs the ghost tail of
    the allocation (its extra rows are all-zero holes), and the phantom bins of
    the power-of-2 histogram can never win the consumers' expert lookup
    ``e = sum(offsets_padded <= tile_base)`` because every tile base is
    strictly below ``S_PAD_UB``.
    """
    nrow_tiles = ct.cdiv(NBLOCKS, TILE_B)

    total = ct.zeros((1, TILE_E), dtype=ct.float32)
    for i in range(nrow_tiles):
        c = ct.astype(ct.load(counts, index=(i, 0), shape=(TILE_B, TILE_E), padding_mode=PAD_ZERO), ct.float32)
        total = ct.add(total, ct.sum(c, axis=0, keepdims=True))

    bin_incl = ct.cumsum(total, axis=1)
    ct.store(offsets, index=(0,), tile=ct.astype(ct.reshape(bin_incl, (TILE_E,)), ct.int32), allow_tma=False)

    # PAD_M is a power of two, so the fp32 division below is exact and the
    # ceil-to-multiple is bit-correct for any count reachable here (< 2^24).
    pad_size = ct.mul(ct.ceil(ct.truediv(total, float(PAD_M))), float(PAD_M))
    pad_incl = ct.cumsum(pad_size, axis=1)
    running = ct.sub(pad_incl, pad_size)  # padded exclusive prefix over bins

    cols = ct.reshape(ct.arange(TILE_E, dtype=ct.int32), (1, TILE_E))
    last = ct.full((1, TILE_E), NUM_EXPERTS - 1, dtype=ct.int32)
    opad = ct.where(ct.greater_equal(cols, last), ct.full((1, TILE_E), float(S_PAD_UB), dtype=ct.float32), pad_incl)
    ct.store(offsets_padded, index=(0,), tile=ct.astype(ct.reshape(opad, (TILE_E,)), ct.int32), allow_tma=False)

    for i in range(nrow_tiles):
        c = ct.astype(ct.load(counts, index=(i, 0), shape=(TILE_B, TILE_E), padding_mode=PAD_ZERO), ct.float32)
        block_excl = ct.sub(ct.cumsum(c, axis=0), c)
        ct.store(block_base, index=(i, 0), tile=ct.astype(ct.add(block_excl, running), ct.int32), allow_tma=False)
        running = ct.add(running, ct.sum(c, axis=0, keepdims=True))


@ct.kernel
def _scatter_kernel(
    ids,
    block_base,
    perm,
    inv_perm,
    row_src,
    S: ConstInt,
    TOP_K: ConstInt,
    NUM_EXPERTS: ConstInt,
    TILE_S: ConstInt,
    TILE_E: ConstInt,
):
    """Place every (token, slot) pair at its sorted position.

    Rank inside a tile is computed with a one-hot prefix sum rather than an
    atomic cursor, which is what keeps `perm` reproducible.
    """
    bid = ct.bid(0)
    nblocks = ct.num_blocks(0)
    ntiles = ct.cdiv(S, TILE_S)

    bins = ct.reshape(ct.arange(TILE_E, dtype=ct.int32), (1, TILE_E))
    row_base = ct.reshape(ct.arange(TILE_S, dtype=ct.int32), (TILE_S, 1))
    cursor = ct.astype(ct.load(block_base, index=(bid, 0), shape=(1, TILE_E), padding_mode=PAD_ZERO), ct.float32)

    per_block = ct.cdiv(ntiles, nblocks)
    t_start = bid * per_block

    for i in range(per_block):
        t = t_start + i
        raw = ct.load(ids, index=(t,), shape=(TILE_S,), padding_mode=PAD_ZERO)
        e = ct.reshape(ct.astype(raw, ct.int32), (TILE_S, 1))
        rows = ct.add(ct.full((TILE_S, 1), t * TILE_S, dtype=ct.int32), row_base)
        in_range = ct.less(rows, ct.full((TILE_S, 1), S, dtype=ct.int32))
        # Sentinels (expert id >= num_experts) get no sorted slot.
        keep = in_range & ct.less(e, ct.full((TILE_S, 1), NUM_EXPERTS, dtype=ct.int32))
        onehot = ct.where(ct.equal(e, bins) & keep, 1.0, 0.0)

        # rank within this tile = number of earlier rows in the tile with the same bin.
        rank_all = ct.sub(ct.cumsum(onehot, axis=0), onehot)
        # onehot selects the single column belonging to this row, so the row-sum
        # picks out both the rank and the cursor for that row's bin.
        rank = ct.sum(ct.mul(onehot, rank_all), axis=1, keepdims=True)
        base = ct.sum(ct.mul(onehot, cursor), axis=1, keepdims=True)
        pos = ct.astype(ct.add(base, rank), ct.int32)

        # Steer padded rows to index -1 so check_bounds drops the write rather
        # than corrupting position 0; sentinels additionally record -1 so the
        # consumer can skip them.
        neg = ct.full((TILE_S, 1), -1, dtype=ct.int32)
        flat = ct.where(in_range, ct.reshape(rows, (TILE_S, 1)), neg)
        pos_i = ct.where(keep, ct.reshape(pos, (TILE_S, 1)), neg)

        ct.scatter(perm, (pos_i,), flat, check_bounds=True)
        ct.scatter(inv_perm, (flat,), pos_i, check_bounds=True)
        ct.scatter(row_src, (pos_i,), ct.floordiv(flat, ct.full((TILE_S, 1), TOP_K, dtype=ct.int32)), check_bounds=True)

        cursor = ct.add(cursor, ct.sum(onehot, axis=0, keepdims=True))


@dataclass
class RoutingPlan:
    """Everything the expert GEMMs need to walk the token/expert pairs in group order."""

    offsets: Tensor  # (num_experts,) int32, inclusive cumulative row counts (real, unpadded)
    perm: Tensor  # (S,) int32, sorted position -> original flat (token*top_k + slot)
    inv_perm: Tensor  # (S,) int32, original flat -> sorted position
    row_src: Tensor  # (S,) int32, sorted position -> token index
    num_tokens: int
    top_k: int
    num_experts: int
    # Tile-aligned padded layout (only when build_routing(..., tile_m=...) is used).
    # perm/row_src are then (s_pad,) with -1 at padding holes, and offsets_padded
    # is the (num_experts,) padded inclusive group end (last entry == s_pad).
    # offsets_padded_full keeps the power-of-2-sized buffer the kernels load whole.
    offsets_padded: Tensor | None = None
    offsets_padded_full: Tensor | None = None
    tile_m: int | None = None
    s_pad: int = 0


_cfg_cache: dict = {}


_SCAN_TILE_B = 32  # rows of the histogram the scan CTA folds in at a time

# The scatter kernel's one-hot rank tile is (tile_s, tile_e) fp32 and the scan
# kernel streams (tile_b, tile_e) fp32 rows; both must stay within the SMEM
# budget. 16384 elements (64 KB fp32) is the largest size validated across the
# MoE shapes (128 experts x 128 rows), so wide-bin users (CSA dKV routing at
# tile_e = 2048) shrink the row tile instead: tile_s = 8, tile_b = 8. Bins at
# or below 256 keep the exact pre-existing tile choices/codegen.
_MAX_TILE_ELEMS = 16384


def _row_tiles_for(tile_e: int) -> tuple[int, int]:
    """(tile_s, scan_tile_b) for a histogram width of ``tile_e`` bins."""
    if tile_e <= 128:
        return 128, _SCAN_TILE_B
    if tile_e <= 256:
        return 64, _SCAN_TILE_B
    budget = max(8, _MAX_TILE_ELEMS // tile_e)
    return budget, min(_SCAN_TILE_B, budget)


def _blocks_for(s: int, tile_s: int) -> int:
    return max(1, min(get_sm_count(), (s + tile_s - 1) // tile_s))


def build_routing(top_k_index: Tensor, num_experts: int, tile_m: int | None = None) -> RoutingPlan:
    """Counting sort of ``top_k_index`` into expert-major order.

    Args:
        top_k_index: (num_tokens, top_k) integer expert ids. Values >= num_experts
            are treated as expert-parallel sentinels and sorted past the last group.
        num_experts: number of local experts.
        tile_m: if given (power of two), produce the tile-aligned padded layout:
            every expert group's base offset is a multiple of ``tile_m`` and
            ``perm`` / ``row_src`` are allocated at ``s_pad`` rows, prefilled
            with -1 so holes are marked. ``None`` keeps the compact layout.
    """
    num_tokens, top_k = top_k_index.shape
    s = num_tokens * top_k
    device = top_k_index.device

    ids = top_k_index.reshape(-1)
    if ids.dtype != torch.int64:
        # tileiras hangs (>150 s) compiling _scatter_kernel specialized for
        # int32 ids at (tile_s=128, tile_e=128) — the exact 128-expert shape —
        # while the int64 specialization compiles in ~1.4 s. HF routers emit
        # int64 (torch.topk), so normalize instead of gambling on dtype.
        # See docs/tileir_bug_report.md bug 4.
        ids = ids.long()
    if not ids.is_contiguous():
        ids = ids.contiguous()

    tile_e = next_power_of_2(num_experts)
    tile_s, scan_tile_b = _row_tiles_for(tile_e)
    nblocks = _blocks_for(s, tile_s)

    counts = torch.zeros((nblocks, tile_e), device=device, dtype=torch.int32)
    block_base = torch.empty((nblocks, tile_e), device=device, dtype=torch.int32)
    offsets_buf = torch.empty(tile_e, device=device, dtype=torch.int32)
    stream = torch.cuda.current_stream()
    ct.launch(stream, (nblocks,), _count_kernel, (ids, counts, s, num_experts, tile_s, tile_e))

    if tile_m is None:
        s_pad = s
        offsets_padded_buf = None
        perm = torch.empty(s, device=device, dtype=torch.int32)
        row_src = torch.empty(s, device=device, dtype=torch.int32)
        inv_perm = torch.empty(s, device=device, dtype=torch.int32)
        ct.launch(stream, (1,), _scan_kernel, (counts, block_base, offsets_buf, nblocks, scan_tile_b, tile_e))
    else:
        if tile_m & (tile_m - 1):
            raise ValueError(f"tile_m must be a power of two, got {tile_m}")
        # Upper bound on the padded total, rounded up to a whole number of
        # m-tiles so the consumers' grid covers the entire allocation.
        s_pad = tile_m * ((s + tile_m - 1) // tile_m + num_experts)
        offsets_padded_buf = torch.empty(tile_e, device=device, dtype=torch.int32)
        perm = torch.full((s_pad,), -1, device=device, dtype=torch.int32)
        row_src = torch.full((s_pad,), -1, device=device, dtype=torch.int32)
        inv_perm = torch.full((s,), -1, device=device, dtype=torch.int32)
        ct.launch(
            stream,
            (1,),
            _scan_padded_kernel,
            (
                counts,
                block_base,
                offsets_buf,
                offsets_padded_buf,
                nblocks,
                scan_tile_b,
                tile_e,
                tile_m,
                s_pad,
                num_experts,
            ),
        )

    ct.launch(
        stream,
        (nblocks,),
        _scatter_kernel,
        (ids, block_base, perm, inv_perm, row_src, s, top_k, num_experts, tile_s, tile_e),
    )

    return RoutingPlan(
        offsets=offsets_buf[:num_experts],
        perm=perm,
        inv_perm=inv_perm,
        row_src=row_src,
        num_tokens=num_tokens,
        top_k=top_k,
        num_experts=num_experts,
        offsets_padded=None if offsets_padded_buf is None else offsets_padded_buf[:num_experts],
        offsets_padded_full=offsets_padded_buf,
        tile_m=tile_m,
        s_pad=s_pad,
    )
