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

    offsets: Tensor  # (num_experts,) int32, inclusive cumulative row counts
    perm: Tensor  # (S,) int32, sorted position -> original flat (token*top_k + slot)
    inv_perm: Tensor  # (S,) int32, original flat -> sorted position
    row_src: Tensor  # (S,) int32, sorted position -> token index
    num_tokens: int
    top_k: int
    num_experts: int


_cfg_cache: dict = {}


_SCAN_TILE_B = 32  # rows of the histogram the scan CTA folds in at a time


def _blocks_for(s: int, tile_s: int) -> int:
    return max(1, min(get_sm_count(), (s + tile_s - 1) // tile_s))


def build_routing(top_k_index: Tensor, num_experts: int) -> RoutingPlan:
    """Counting sort of ``top_k_index`` into expert-major order.

    Args:
        top_k_index: (num_tokens, top_k) integer expert ids. Values >= num_experts
            are treated as expert-parallel sentinels and sorted past the last group.
        num_experts: number of local experts.
    """
    num_tokens, top_k = top_k_index.shape
    s = num_tokens * top_k
    device = top_k_index.device

    ids = top_k_index.reshape(-1)
    if not ids.is_contiguous():
        ids = ids.contiguous()

    tile_e = next_power_of_2(num_experts)
    tile_s = 64 if tile_e > 128 else 128
    nblocks = _blocks_for(s, tile_s)

    counts = torch.zeros((nblocks, tile_e), device=device, dtype=torch.int32)
    block_base = torch.empty((nblocks, tile_e), device=device, dtype=torch.int32)
    offsets_pad = torch.empty(tile_e, device=device, dtype=torch.int32)
    perm = torch.empty(s, device=device, dtype=torch.int32)
    inv_perm = torch.empty(s, device=device, dtype=torch.int32)
    row_src = torch.empty(s, device=device, dtype=torch.int32)

    stream = torch.cuda.current_stream()
    ct.launch(stream, (nblocks,), _count_kernel, (ids, counts, s, num_experts, tile_s, tile_e))
    ct.launch(stream, (1,), _scan_kernel, (counts, block_base, offsets_pad, nblocks, _SCAN_TILE_B, tile_e))
    ct.launch(
        stream,
        (nblocks,),
        _scatter_kernel,
        (ids, block_base, perm, inv_perm, row_src, s, top_k, num_experts, tile_s, tile_e),
    )

    return RoutingPlan(
        offsets=offsets_pad[:num_experts],
        perm=perm,
        inv_perm=inv_perm,
        row_src=row_src,
        num_tokens=num_tokens,
        top_k=top_k,
        num_experts=num_experts,
    )
