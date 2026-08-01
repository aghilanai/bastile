"""Fused CuTile MoE expert kernels (forward + backward) for cohere2_moe.

Replaces the ``grouped_mm`` expert path in ``transformers.integrations.moe``,
whose permutation scaffolding (gather / masked_fill / weight-mul / inverse
permute / top-k reduction) costs 2-3x the GEMM time. Here the scaffolding is
fused into the GEMM prologues/epilogues over a *tile-aligned padded* sorted
layout (see ``routing.build_routing(tile_m=...)``): every m-tile lies entirely
inside one expert group, so each block resolves its expert once via
``e = sum(offsets_padded <= tile_base)`` and streams straight through.

Forward (out = sum_j w_j * (silu(x W_gate^T) * (x W_up^T)) W_down^T):
  F1  gate_up GEMM with a gather prologue: hidden rows arrive through
      ``row_src`` (holes and EP sentinels are -1 and gather exact zeros);
      stores the bf16 pre-activations, saved for backward.
  SW  ``inter = silu(gate) * up`` elementwise pass (fast-math sigmoid).
  F2  down GEMM over the sorted layout -> unweighted ``down_out`` (saved).
  R1  per-token combine: out[t] = sum_j w[t,j] * down_out[inv_perm[t,j]],
      fp32 accumulation in a fixed slot order (deterministic, matches the
      upstream ``view().sum(1)`` reduction; inv_perm == -1 contributes zero).

Backward:
  B0a streaming pass over the sorted layout: d_down_out = w * grad_out[token]
      and x_sorted = hidden[token] (zeros at holes/sentinels).
  B0b token-major routing-weight grad: dw[t, j] = dot(grad_out[t],
      down_out[inv_perm[t, j]]) — one writer per slot, no atomics.
  B2  down dgrad -> d_inter;  SW' exact SwiGLU backward -> d_gateup.
  B3  up dgrad -> d_x_sorted.
  R2  d_hidden[t] = sum_j d_x_sorted[inv_perm[t,j]] (fp32, fixed order).
  Weight grads run as two ``F.grouped_mm`` 2Dx2D->3D calls with
  ``offs = offsets_padded``: padding holes are all-zero rows, so they add
  exactly nothing, and the per-group row order is the deterministic counting
  sort's.

Structure notes (all measured on GB200, S = 64K): each GEMM keeps TWO fp32
accumulators over ADJACENT 256-wide N tiles — distant column pairs (e.g.
fusing gate with its matching up column 768 apart, or SwiGLU epilogues that
store both halves) collapse TMA/L2 locality and measured 2-3.5x slower, which
is why the SwiGLU passes are standalone. GEMM grids are 1D with a GROUP_M
swizzle so an expert's weight slab is fetched into L2 once, and the in-loop
loads carry ``latency=10`` hints (+13% on F1). TK and GROUP_M are picked per
shape bucket by ``bastile.autotune``.

Determinism: every reduction is either a fixed-order in-kernel loop or a
cuBLAS-style GEMM over a bit-reproducible row layout. No float atomics.
"""

import cuda.tile as ct
import torch
from cuda.tile._numeric_semantics import RoundingMode as _RMd
from torch import Tensor

from ...autotune import autotune, pow2_bucket
from ..utils import next_power_of_2
from .routing import build_routing

ConstInt = ct.Constant[int]
ConstFloat = ct.Constant[float]
PAD_ZERO = ct.PaddingMode.ZERO
_RM_APPROX = _RMd.APPROX
_INV_LOG2 = 1.4426950408889634  # 1 / ln(2): sigmoid via exp2 (SFU-native on Blackwell)

# GEMM tile sizes, measured on GB200 (see scripts/probe_cutile_gemm.py and the
# report in the PR): a single 128x128 accumulator only reaches ~300 TFLOPS,
# while keeping TWO 128x256 fp32 accumulators live in tensor memory and issuing
# two mmas per K step pipelines to 870-1280 TFLOPS. F1 pairs gate+up columns on
# one gathered A tile; F2/B3 pair two adjacent N tiles of the same output.
# Shallow K steps (32) beat 64/128 because they overlap better with the wide
# accumulators. TILE_M drops to 64 for small batches so the per-expert padding
# waste (E * TILE_M / 2 expected rows) stays small relative to S and enough
# m-tiles exist to fill the GPU.
_F1_TN, _F1_TK = 256, 32  # dual adjacent N, N over 2I
_F2_TN, _F2_TK = 256, 32  # dual adjacent N, N over H
_B2_TN, _B2_TK = 128, 64  # dual adjacent N over I (128-pairs so 2*TN divides I = 768)
_B3_TN, _B3_TK = 256, 32  # dual adjacent N, N over H
_SWI_TN = 256  # column tile of the standalone SwiGLU forward pass (must divide I)
_SMALL_S = 32768  # below this many (token, expert) pairs, use TILE_M = 64
# m-tiles walked before advancing N in the swizzled 1D grid; ~ the number of
# m-tiles a 512-row expert group spans, so one expert's weights stay in L2.
_GROUP_M = 8

# Autotune search space for the GEMM kernels: TILE_M is pinned by the routing
# plan's padded layout and TILE_N by the divisibility of I/H, so only the K
# depth and the swizzle group are searched (first entry = measured GB200
# default, also the fallback). TK=64 tends to win at small S where the K loop
# is latency- rather than bandwidth-limited.
_F1_CANDIDATES = [{"tk": 32, "gm": 8}, {"tk": 64, "gm": 8}, {"tk": 32, "gm": 16}]
_F2_CANDIDATES = [{"tk": 32, "gm": 8}, {"tk": 64, "gm": 8}]
_B2_CANDIDATES = [{"tk": 64, "gm": 8}, {"tk": 32, "gm": 8}]
_B3_CANDIDATES = [{"tk": 32, "gm": 8}, {"tk": 64, "gm": 8}]


def _pick_tile_m(s: int) -> int:
    return 64 if s < _SMALL_S else 128


# Bandwidth-kernel tiles (all swept on GB200 at S = 64K):
_SWI_TM = 64  # row tile of the standalone SwiGLU fwd/bwd passes (divides any s_pad)
_COMB_T = 32  # combine (R1/R2): tokens per block
_COMB_H = 256  # combine (R1/R2): hidden columns per block
_DOT_T = 16  # router-weight dot: tokens per block
_DOT_H = 512  # router-weight dot: hidden columns per strip
_B0_H = 256  # backward streaming pass: hidden columns per block


@ct.function
def _expert_of_tile(offsets_padded, tile_base: int, TILE_E: ConstInt, NUM_EXPERTS: ConstInt) -> int:
    """Expert owning the m-tile starting at ``tile_base`` in the padded layout.

    Every padded group end at or below the tile base means one more group lies
    entirely behind us. Bins >= NUM_EXPERTS - 1 hold ``s_pad`` (see the scan
    kernel), which is strictly above any tile base, so e never exceeds E - 1.
    """
    offs = ct.load(offsets_padded, index=(0,), shape=(TILE_E,), padding_mode=PAD_ZERO)
    behind = ct.where(ct.less_equal(offs, ct.full((TILE_E,), tile_base, dtype=ct.int32)), 1, 0)
    e = ct.sum(behind, axis=0)
    return min(e.item(), NUM_EXPERTS - 1)


@ct.kernel
def _f1_gateup(
    hidden,  # (T, H) bf16
    row_src,  # (s_pad,) int32, -1 at holes/ghosts
    offsets_padded,  # (TILE_E,) int32 padded inclusive group ends
    gate_up_proj,  # (E, 2I, H) bf16
    gateup,  # (s_pad, 2I) bf16 out: pre-activations
    H: ConstInt,
    TILE_M: ConstInt,
    TILE_N: ConstInt,
    TILE_K: ConstInt,
    TILE_E: ConstInt,
    NUM_EXPERTS: ConstInt,
    NUM_BID_N: ConstInt,
    GROUP_M: ConstInt,
):
    """Gathered rows @ gate_up_proj[e].T over two ADJACENT N tiles (dual acc).

    Pairing the gate column block with its matching up block (768 columns
    apart) instead measured 3x slower: the two distant B streams defeat the
    L2/TMA locality that adjacent 2*TILE_N-wide slabs get. So this kernel is a
    plain dual-N GEMM over the full 2I output and the SwiGLU epilogue lives in
    ``_swiglu_fwd``, which re-reads the pre-activations once (bandwidth-cheap
    next to the 190 us this structure saves at S = 64K).
    """
    # L2 swizzle: consecutive CTAs walk GROUP_M m-tiles (usually one expert's
    # whole group) before advancing N, so an expert's weight slice is loaded
    # once into L2 and reused by every m-tile that needs it.
    bid = ct.bid(0)
    num_bid_m = ct.num_blocks(0) // NUM_BID_N
    group = GROUP_M * NUM_BID_N
    first_m = (bid // group) * GROUP_M
    gsz = min(num_bid_m - first_m, GROUP_M)
    m_blk = first_m + (bid % group) % gsz
    n_blk = (bid % group) // gsz

    rows = ct.astype(ct.load(row_src, index=(m_blk,), shape=(TILE_M,), padding_mode=PAD_ZERO), ct.int32)
    ghost = ct.max(rows, axis=0)
    if ghost.item() < 0:
        # Whole tile is padding (ghost tail past the last real group): the
        # buffers must still read zero for the grouped wgrad, but no FLOPs.
        zero = ct.zeros((TILE_M, TILE_N), dtype=gateup.dtype)
        ct.store(gateup, index=(m_blk, 2 * n_blk), tile=zero, allow_tma=False)
        ct.store(gateup, index=(m_blk, 2 * n_blk + 1), tile=zero, allow_tma=False)
        return

    e = _expert_of_tile(offsets_padded, m_blk * TILE_M, TILE_E, NUM_EXPERTS)
    rows2 = ct.reshape(rows, (TILE_M, 1))
    col_base = ct.reshape(ct.arange(TILE_K, dtype=ct.int32), (1, TILE_K))

    acc0 = ct.zeros((TILE_M, TILE_N), dtype=ct.float32)
    acc1 = ct.zeros((TILE_M, TILE_N), dtype=ct.float32)
    for k in range(ct.cdiv(H, TILE_K)):
        cols = ct.add(ct.full((1, TILE_K), k * TILE_K, dtype=ct.int32), col_base)
        a = ct.gather(hidden, (rows2, cols), check_bounds=True, padding_value=0.0, latency=10)
        b0 = ct.load(
            gate_up_proj,
            index=(e, k, 2 * n_blk),
            shape=(1, TILE_K, TILE_N),
            order=(0, 2, 1),
            padding_mode=PAD_ZERO,
            latency=10,
        )
        acc0 = ct.mma(a, ct.reshape(b0, (TILE_K, TILE_N)), acc0)
        b1 = ct.load(
            gate_up_proj,
            index=(e, k, 2 * n_blk + 1),
            shape=(1, TILE_K, TILE_N),
            order=(0, 2, 1),
            padding_mode=PAD_ZERO,
            latency=10,
        )
        acc1 = ct.mma(a, ct.reshape(b1, (TILE_K, TILE_N)), acc1)

    ct.store(gateup, index=(m_blk, 2 * n_blk), tile=ct.astype(acc0, gateup.dtype), allow_tma=False)
    ct.store(gateup, index=(m_blk, 2 * n_blk + 1), tile=ct.astype(acc1, gateup.dtype), allow_tma=False)


@ct.kernel
def _swiglu_fwd(
    gateup,  # (s_pad, 2I) bf16 pre-activations
    inter,  # (s_pad, I) bf16 out
    I_TILES: ConstInt,  # I // TILE_N
    TILE_M: ConstInt,
    TILE_N: ConstInt,
    HAS_LIMIT: ConstInt,  # compile-time switch: 0 keeps the plain SwiGLU codegen
    LIMIT: ConstFloat,  # clamp bound (only read when HAS_LIMIT != 0)
):
    """inter = silu(gate) * up in fp32. Hole rows are 0 -> silu(0) * 0 = 0.

    Fast-math sigmoid (exp2 + approx reciprocal + flush-to-zero, like the
    house swiglu forward): 15% faster here and bit-identical after the bf16
    round. The backward pass keeps exact math, also like the house kernel.

    HAS_LIMIT enables DeepSeek-V4's clamped SwiGLU (gate.clamp(max=LIMIT),
    up.clamp(-LIMIT, LIMIT) before silu(gate) * up). It is a compile-time
    constant, so the HAS_LIMIT == 0 specialization generates the exact same
    code as before the switch existed. LIMIT > 0 keeps holes exact zeros
    (clamp(0) == 0 -> silu(0) * 0 = 0).
    """
    m_blk = ct.bid(0)
    n_blk = ct.bid(1)
    g = ct.astype(ct.load(gateup, index=(m_blk, n_blk), shape=(TILE_M, TILE_N), padding_mode=PAD_ZERO), ct.float32)
    u = ct.astype(
        ct.load(gateup, index=(m_blk, n_blk + I_TILES), shape=(TILE_M, TILE_N), padding_mode=PAD_ZERO), ct.float32
    )
    if HAS_LIMIT:
        g = ct.minimum(g, LIMIT)
        u = ct.minimum(ct.maximum(u, -LIMIT), LIMIT)
    den = ct.add(1.0, ct.exp2(ct.mul(g, -_INV_LOG2, flush_to_zero=True)), flush_to_zero=True)
    sig = ct.truediv(1.0, den, flush_to_zero=True, rounding_mode=_RM_APPROX)
    silu_up = ct.mul(ct.mul(g, sig, flush_to_zero=True), u, flush_to_zero=True)
    ct.store(inter, index=(m_blk, n_blk), tile=ct.astype(silu_up, inter.dtype), allow_tma=False)


@ct.kernel
def _f2_down(
    inter,  # (s_pad, I) bf16
    row_src,  # (s_pad,) int32
    offsets_padded,  # (TILE_E,) int32
    down_proj,  # (E, H, I) bf16
    down_out,  # (s_pad, H) bf16 out (unweighted)
    INTER: ConstInt,
    TILE_M: ConstInt,
    TILE_N: ConstInt,
    TILE_K: ConstInt,
    TILE_E: ConstInt,
    NUM_EXPERTS: ConstInt,
    NUM_BID_N: ConstInt,
    GROUP_M: ConstInt,
):
    """inter @ down_proj[e].T with two adjacent N tiles per block (dual acc)."""
    # L2 swizzle: consecutive CTAs walk GROUP_M m-tiles (usually one expert's
    # whole group) before advancing N, so an expert's weight slice is loaded
    # once into L2 and reused by every m-tile that needs it.
    bid = ct.bid(0)
    num_bid_m = ct.num_blocks(0) // NUM_BID_N
    group = GROUP_M * NUM_BID_N
    first_m = (bid // group) * GROUP_M
    gsz = min(num_bid_m - first_m, GROUP_M)
    m_blk = first_m + (bid % group) % gsz
    n_blk = (bid % group) // gsz

    rows = ct.astype(ct.load(row_src, index=(m_blk,), shape=(TILE_M,), padding_mode=PAD_ZERO), ct.int32)
    ghost = ct.max(rows, axis=0)
    if ghost.item() < 0:
        zero = ct.zeros((TILE_M, TILE_N), dtype=down_out.dtype)
        ct.store(down_out, index=(m_blk, 2 * n_blk), tile=zero, allow_tma=False)
        ct.store(down_out, index=(m_blk, 2 * n_blk + 1), tile=zero, allow_tma=False)
        return

    e = _expert_of_tile(offsets_padded, m_blk * TILE_M, TILE_E, NUM_EXPERTS)

    acc0 = ct.zeros((TILE_M, TILE_N), dtype=ct.float32)
    acc1 = ct.zeros((TILE_M, TILE_N), dtype=ct.float32)
    for k in range(ct.cdiv(INTER, TILE_K)):
        a = ct.load(inter, index=(m_blk, k), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10)
        b0 = ct.load(
            down_proj,
            index=(e, k, 2 * n_blk),
            shape=(1, TILE_K, TILE_N),
            order=(0, 2, 1),
            padding_mode=PAD_ZERO,
            latency=10,
        )
        acc0 = ct.mma(a, ct.reshape(b0, (TILE_K, TILE_N)), acc0)
        b1 = ct.load(
            down_proj,
            index=(e, k, 2 * n_blk + 1),
            shape=(1, TILE_K, TILE_N),
            order=(0, 2, 1),
            padding_mode=PAD_ZERO,
            latency=10,
        )
        acc1 = ct.mma(a, ct.reshape(b1, (TILE_K, TILE_N)), acc1)

    ct.store(down_out, index=(m_blk, 2 * n_blk), tile=ct.astype(acc0, down_out.dtype), allow_tma=False)
    ct.store(down_out, index=(m_blk, 2 * n_blk + 1), tile=ct.astype(acc1, down_out.dtype), allow_tma=False)


@ct.kernel
def _r1_combine(
    down_out,  # (s_pad, H) bf16
    inv_perm,  # (S,) int32, -1 for EP sentinels
    weights_flat,  # (S,) routing weights
    out,  # (T, H) hidden dtype
    NUM_TOKENS: ConstInt,
    TOP_K: ConstInt,
    COMB_T: ConstInt,
    COMB_H: ConstInt,
):
    t_blk = ct.bid(0)
    h_blk = ct.bid(1)

    t_rows = ct.reshape(
        ct.add(ct.full((COMB_T,), t_blk * COMB_T, dtype=ct.int32), ct.arange(COMB_T, dtype=ct.int32)), (COMB_T, 1)
    )
    h_cols = ct.reshape(
        ct.add(ct.full((COMB_H,), h_blk * COMB_H, dtype=ct.int32), ct.arange(COMB_H, dtype=ct.int32)), (1, COMB_H)
    )

    acc = ct.zeros((COMB_T, COMB_H), dtype=ct.float32)
    # Fixed slot order j = 0..TOP_K-1 reproduces upstream's deterministic
    # view(T, K, H).sum(1). A -1 (sentinel) position gathers zero rows, and the
    # weight is multiplied against that zero, so sentinels contribute nothing
    # regardless of their (nonzero) routing weight — same as upstream's post-mask.
    for j in range(TOP_K):
        slot = ct.add(
            ct.mul(t_rows, ct.full((COMB_T, 1), TOP_K, dtype=ct.int32)), ct.full((COMB_T, 1), j, dtype=ct.int32)
        )
        pos = ct.astype(ct.gather(inv_perm, (slot,), check_bounds=True, padding_value=-1), ct.int32)
        w = ct.astype(ct.gather(weights_flat, (slot,), check_bounds=True, padding_value=0.0), ct.float32)
        d = ct.gather(down_out, (pos, h_cols), check_bounds=True, padding_value=0.0)
        acc = ct.add(acc, ct.mul(ct.astype(d, ct.float32), w))

    ct.store(out, index=(t_blk, h_blk), tile=ct.astype(acc, out.dtype), allow_tma=False)


@ct.kernel
def _b0_scatter_rows(
    grad_out,  # (T, H) bf16
    hidden,  # (T, H) bf16
    row_src,  # (s_pad,) int32
    perm,  # (s_pad,) int32
    weights_flat,  # (S,) routing weights
    d_down_out,  # (s_pad, H) bf16 out
    x_sorted,  # (s_pad, H) bf16 out
    TILE_M: ConstInt,
    TILE_H: ConstInt,
):
    """Pure streaming pass over the sorted layout, fully parallel in (m, h).

    d_down_out[r] = w[perm[r]] * grad_out[row_src[r]]; x_sorted[r] = hidden[row_src[r]].
    Holes/ghosts have row_src == perm == -1: the gathers pad with exact zeros
    (and w = 0), which is what the grouped wgrads need padding rows to be.
    """
    m_blk = ct.bid(0)
    h_blk = ct.bid(1)

    rows = ct.reshape(
        ct.astype(ct.load(row_src, index=(m_blk,), shape=(TILE_M,), padding_mode=PAD_ZERO), ct.int32), (TILE_M, 1)
    )
    p = ct.reshape(
        ct.astype(ct.load(perm, index=(m_blk,), shape=(TILE_M,), padding_mode=PAD_ZERO), ct.int32), (TILE_M, 1)
    )
    w = ct.astype(ct.gather(weights_flat, (p,), check_bounds=True, padding_value=0.0), ct.float32)

    cols = ct.reshape(
        ct.add(ct.full((TILE_H,), h_blk * TILE_H, dtype=ct.int32), ct.arange(TILE_H, dtype=ct.int32)), (1, TILE_H)
    )
    go = ct.astype(ct.gather(grad_out, (rows, cols), check_bounds=True, padding_value=0.0), ct.float32)
    ct.store(d_down_out, index=(m_blk, h_blk), tile=ct.astype(go * w, d_down_out.dtype), allow_tma=False)
    x = ct.gather(hidden, (rows, cols), check_bounds=True, padding_value=0.0)
    ct.store(x_sorted, index=(m_blk, h_blk), tile=x, allow_tma=False)


@ct.kernel
def _b0_router_dot(
    grad_out,  # (T, H) bf16
    down_out,  # (s_pad, H) bf16
    inv_perm,  # (S,) int32
    dw_router_flat,  # (S,) fp32 out
    H: ConstInt,
    TOP_K: ConstInt,
    COMB_T: ConstInt,
    COMB_H: ConstInt,
):
    """Routing-weight grad, token-major: dw[t, j] = dot(grad_out[t], down_out[inv_perm[t, j]]).

    Grid is (token tiles, top_k); each block owns one (token block, slot)
    column, reduces over H in a fixed strip order (deterministic), and is the
    single writer of its dw slots. EP sentinels (inv_perm == -1) gather zero
    rows and therefore get an exactly-zero gradient, matching upstream's
    post-weighting sentinel mask.
    """
    t_blk = ct.bid(0)
    j = ct.bid(1)

    t_rows = ct.reshape(
        ct.add(ct.full((COMB_T,), t_blk * COMB_T, dtype=ct.int32), ct.arange(COMB_T, dtype=ct.int32)), (COMB_T, 1)
    )
    slot = ct.add(ct.mul(t_rows, ct.full((COMB_T, 1), TOP_K, dtype=ct.int32)), ct.full((COMB_T, 1), j, dtype=ct.int32))
    pos = ct.astype(ct.gather(inv_perm, (slot,), check_bounds=True, padding_value=-1), ct.int32)

    col_base = ct.reshape(ct.arange(COMB_H, dtype=ct.int32), (1, COMB_H))
    dot = ct.zeros((COMB_T, 1), dtype=ct.float32)
    for h in range(ct.cdiv(H, COMB_H)):
        cols = ct.add(ct.full((1, COMB_H), h * COMB_H, dtype=ct.int32), col_base)
        go = ct.astype(ct.gather(grad_out, (t_rows, cols), check_bounds=True, padding_value=0.0), ct.float32)
        d = ct.astype(ct.gather(down_out, (pos, cols), check_bounds=True, padding_value=0.0), ct.float32)
        dot = ct.add(dot, ct.sum(go * d, axis=1, keepdims=True))

    # Rows past num_tokens have slot >= S and are dropped by check_bounds.
    ct.scatter(dw_router_flat, (slot,), dot, check_bounds=True)


@ct.kernel
def _b2_down_dgrad(
    d_down_out,  # (s_pad, H) bf16
    row_src,  # (s_pad,) int32
    offsets_padded,  # (TILE_E,) int32
    down_proj,  # (E, H, I) bf16
    d_inter,  # (s_pad, I) bf16 out
    H: ConstInt,
    TILE_M: ConstInt,
    TILE_N: ConstInt,
    TILE_K: ConstInt,
    TILE_E: ConstInt,
    NUM_EXPERTS: ConstInt,
    NUM_BID_N: ConstInt,
    GROUP_M: ConstInt,
):
    """d_inter = d_down_out @ down_proj[e], dual adjacent N tiles per block.

    The SwiGLU backward lives in ``_swiglu_bwd``: fusing it here (4 extra
    loads/stores at columns 768 apart in the epilogue) measured 3.5x slower
    than this pure GEMM plus the separate elementwise pass.
    """
    # L2 swizzle: consecutive CTAs walk GROUP_M m-tiles (usually one expert's
    # whole group) before advancing N, so an expert's weight slice is loaded
    # once into L2 and reused by every m-tile that needs it.
    bid = ct.bid(0)
    num_bid_m = ct.num_blocks(0) // NUM_BID_N
    group = GROUP_M * NUM_BID_N
    first_m = (bid // group) * GROUP_M
    gsz = min(num_bid_m - first_m, GROUP_M)
    m_blk = first_m + (bid % group) % gsz
    n_blk = (bid % group) // gsz

    rows = ct.astype(ct.load(row_src, index=(m_blk,), shape=(TILE_M,), padding_mode=PAD_ZERO), ct.int32)
    ghost = ct.max(rows, axis=0)
    if ghost.item() < 0:
        zero = ct.zeros((TILE_M, TILE_N), dtype=d_inter.dtype)
        ct.store(d_inter, index=(m_blk, 2 * n_blk), tile=zero, allow_tma=False)
        ct.store(d_inter, index=(m_blk, 2 * n_blk + 1), tile=zero, allow_tma=False)
        return

    e = _expert_of_tile(offsets_padded, m_blk * TILE_M, TILE_E, NUM_EXPERTS)

    acc0 = ct.zeros((TILE_M, TILE_N), dtype=ct.float32)
    acc1 = ct.zeros((TILE_M, TILE_N), dtype=ct.float32)
    for k in range(ct.cdiv(H, TILE_K)):
        a = ct.load(d_down_out, index=(m_blk, k), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10)
        b0 = ct.load(down_proj, index=(e, k, 2 * n_blk), shape=(1, TILE_K, TILE_N), padding_mode=PAD_ZERO, latency=10)
        acc0 = ct.mma(a, ct.reshape(b0, (TILE_K, TILE_N)), acc0)
        b1 = ct.load(
            down_proj, index=(e, k, 2 * n_blk + 1), shape=(1, TILE_K, TILE_N), padding_mode=PAD_ZERO, latency=10
        )
        acc1 = ct.mma(a, ct.reshape(b1, (TILE_K, TILE_N)), acc1)

    ct.store(d_inter, index=(m_blk, 2 * n_blk), tile=ct.astype(acc0, d_inter.dtype), allow_tma=False)
    ct.store(d_inter, index=(m_blk, 2 * n_blk + 1), tile=ct.astype(acc1, d_inter.dtype), allow_tma=False)


@ct.kernel
def _swiglu_bwd(
    d_inter,  # (s_pad, I) bf16
    gateup,  # (s_pad, 2I) bf16 pre-activations
    d_gateup,  # (s_pad, 2I) bf16 out
    I_TILES: ConstInt,  # I // TILE_N
    TILE_M: ConstInt,
    TILE_N: ConstInt,
    HAS_LIMIT: ConstInt,  # compile-time switch: 0 keeps the plain SwiGLU codegen
    LIMIT: ConstFloat,  # clamp bound (only read when HAS_LIMIT != 0)
):
    """SwiGLU backward, exact math like the house swiglu backward kernel:

    d_gate = d_inter * up * sig * (1 + g * (1 - sig)); d_up = d_inter * silu(g).
    Hole rows are zero in d_inter, so both outputs stay zero there.

    The grid's n dimension spans 2 * I_TILES: the first half of the blocks
    writes the d_gate columns, the second half the d_up columns — one store
    per block (dual distant-column stores measured 3x slower).

    HAS_LIMIT enables the clamped-SwiGLU backward. The silu/mul factors are
    evaluated at the CLAMPED g/u, and each output is additionally masked by
    torch.clamp's autograd convention (verified against autograd): the
    gradient passes where the input is within bounds INCLUSIVE of the bound
    itself (g <= LIMIT; -LIMIT <= u <= LIMIT) and is exactly zero outside.
    The bf16 -> fp32 conversion of g/u is exact, so the comparisons match
    what torch.clamp sees in bf16 bit for bit.
    """
    m_blk = ct.bid(0)
    n_blk = ct.bid(1)
    if n_blk < I_TILES:
        di = ct.astype(
            ct.load(d_inter, index=(m_blk, n_blk), shape=(TILE_M, TILE_N), padding_mode=PAD_ZERO), ct.float32
        )
        g = ct.astype(ct.load(gateup, index=(m_blk, n_blk), shape=(TILE_M, TILE_N), padding_mode=PAD_ZERO), ct.float32)
        u = ct.astype(
            ct.load(gateup, index=(m_blk, n_blk + I_TILES), shape=(TILE_M, TILE_N), padding_mode=PAD_ZERO), ct.float32
        )
        if HAS_LIMIT:
            gc = ct.minimum(g, LIMIT)
            uc = ct.minimum(ct.maximum(u, -LIMIT), LIMIT)
            sig = ct.truediv(1.0, ct.add(1.0, ct.exp(-gc)))
            d_gate = di * uc * (sig * (1.0 + gc * (1.0 - sig)))
            d_gate = ct.where(ct.less_equal(g, ct.full((TILE_M, TILE_N), LIMIT, dtype=ct.float32)), d_gate, 0.0)
            ct.store(d_gateup, index=(m_blk, n_blk), tile=ct.astype(d_gate, d_gateup.dtype), allow_tma=False)
        else:
            sig = ct.truediv(1.0, ct.add(1.0, ct.exp(-g)))
            ct.store(
                d_gateup,
                index=(m_blk, n_blk),
                tile=ct.astype(di * u * (sig * (1.0 + g * (1.0 - sig))), d_gateup.dtype),
                allow_tma=False,
            )
    else:
        nb = n_blk - I_TILES
        di = ct.astype(ct.load(d_inter, index=(m_blk, nb), shape=(TILE_M, TILE_N), padding_mode=PAD_ZERO), ct.float32)
        g = ct.astype(ct.load(gateup, index=(m_blk, nb), shape=(TILE_M, TILE_N), padding_mode=PAD_ZERO), ct.float32)
        if HAS_LIMIT:
            u = ct.astype(
                ct.load(gateup, index=(m_blk, n_blk), shape=(TILE_M, TILE_N), padding_mode=PAD_ZERO), ct.float32
            )
            gc = ct.minimum(g, LIMIT)
            sig = ct.truediv(1.0, ct.add(1.0, ct.exp(-gc)))
            lim = ct.full((TILE_M, TILE_N), LIMIT, dtype=ct.float32)
            in_bounds = ct.greater_equal(u, -lim) & ct.less_equal(u, lim)
            d_up = ct.where(in_bounds, di * (gc * sig), 0.0)
            ct.store(d_gateup, index=(m_blk, n_blk), tile=ct.astype(d_up, d_gateup.dtype), allow_tma=False)
        else:
            sig = ct.truediv(1.0, ct.add(1.0, ct.exp(-g)))
            ct.store(d_gateup, index=(m_blk, n_blk), tile=ct.astype(di * (g * sig), d_gateup.dtype), allow_tma=False)


@ct.kernel
def _b3_up_dgrad(
    d_gateup,  # (s_pad, 2I) bf16
    row_src,  # (s_pad,) int32
    offsets_padded,  # (TILE_E,) int32
    gate_up_proj,  # (E, 2I, H) bf16
    d_x_sorted,  # (s_pad, H) bf16 out
    I2: ConstInt,  # 2 * I
    TILE_M: ConstInt,
    TILE_N: ConstInt,
    TILE_K: ConstInt,
    TILE_E: ConstInt,
    NUM_EXPERTS: ConstInt,
    NUM_BID_N: ConstInt,
    GROUP_M: ConstInt,
):
    # L2 swizzle: consecutive CTAs walk GROUP_M m-tiles (usually one expert's
    # whole group) before advancing N, so an expert's weight slice is loaded
    # once into L2 and reused by every m-tile that needs it.
    bid = ct.bid(0)
    num_bid_m = ct.num_blocks(0) // NUM_BID_N
    group = GROUP_M * NUM_BID_N
    first_m = (bid // group) * GROUP_M
    gsz = min(num_bid_m - first_m, GROUP_M)
    m_blk = first_m + (bid % group) % gsz
    n_blk = (bid % group) // gsz

    rows = ct.astype(ct.load(row_src, index=(m_blk,), shape=(TILE_M,), padding_mode=PAD_ZERO), ct.int32)
    ghost = ct.max(rows, axis=0)
    if ghost.item() < 0:
        zero = ct.zeros((TILE_M, TILE_N), dtype=d_x_sorted.dtype)
        ct.store(d_x_sorted, index=(m_blk, 2 * n_blk), tile=zero, allow_tma=False)
        ct.store(d_x_sorted, index=(m_blk, 2 * n_blk + 1), tile=zero, allow_tma=False)
        return

    e = _expert_of_tile(offsets_padded, m_blk * TILE_M, TILE_E, NUM_EXPERTS)

    # d_x = d_gateup @ gate_up_proj[e]  ((S, 2I) @ (2I, H) — direct B tiles),
    # two adjacent N tiles per block (dual acc).
    acc0 = ct.zeros((TILE_M, TILE_N), dtype=ct.float32)
    acc1 = ct.zeros((TILE_M, TILE_N), dtype=ct.float32)
    for k in range(ct.cdiv(I2, TILE_K)):
        a = ct.load(d_gateup, index=(m_blk, k), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10)
        b0 = ct.load(
            gate_up_proj, index=(e, k, 2 * n_blk), shape=(1, TILE_K, TILE_N), padding_mode=PAD_ZERO, latency=10
        )
        acc0 = ct.mma(a, ct.reshape(b0, (TILE_K, TILE_N)), acc0)
        b1 = ct.load(
            gate_up_proj, index=(e, k, 2 * n_blk + 1), shape=(1, TILE_K, TILE_N), padding_mode=PAD_ZERO, latency=10
        )
        acc1 = ct.mma(a, ct.reshape(b1, (TILE_K, TILE_N)), acc1)

    ct.store(d_x_sorted, index=(m_blk, 2 * n_blk), tile=ct.astype(acc0, d_x_sorted.dtype), allow_tma=False)
    ct.store(d_x_sorted, index=(m_blk, 2 * n_blk + 1), tile=ct.astype(acc1, d_x_sorted.dtype), allow_tma=False)


@ct.kernel
def _r2_combine_dx(
    d_x_sorted,  # (s_pad, H) bf16
    inv_perm,  # (S,) int32
    d_hidden,  # (T, H) hidden dtype out
    NUM_TOKENS: ConstInt,
    TOP_K: ConstInt,
    COMB_T: ConstInt,
    COMB_H: ConstInt,
):
    t_blk = ct.bid(0)
    h_blk = ct.bid(1)

    t_rows = ct.reshape(
        ct.add(ct.full((COMB_T,), t_blk * COMB_T, dtype=ct.int32), ct.arange(COMB_T, dtype=ct.int32)), (COMB_T, 1)
    )
    h_cols = ct.reshape(
        ct.add(ct.full((COMB_H,), h_blk * COMB_H, dtype=ct.int32), ct.arange(COMB_H, dtype=ct.int32)), (1, COMB_H)
    )

    acc = ct.zeros((COMB_T, COMB_H), dtype=ct.float32)
    for j in range(TOP_K):
        slot = ct.add(
            ct.mul(t_rows, ct.full((COMB_T, 1), TOP_K, dtype=ct.int32)), ct.full((COMB_T, 1), j, dtype=ct.int32)
        )
        pos = ct.astype(ct.gather(inv_perm, (slot,), check_bounds=True, padding_value=-1), ct.int32)
        d = ct.gather(d_x_sorted, (pos, h_cols), check_bounds=True, padding_value=0.0)
        acc = ct.add(acc, ct.astype(d, ct.float32))

    ct.store(d_hidden, index=(t_blk, h_blk), tile=ct.astype(acc, d_hidden.dtype), allow_tma=False)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


# ---------------------------------------------------------------------------
# Activation recompute policy
# ---------------------------------------------------------------------------
# The non-recompute path saves gateup (s_pad, 2I) + inter (s_pad, I) +
# down_out (s_pad, H) in bf16 — about 8.7 KB per (token, expert) row for the
# North-Mini geometry (I = 768, H = 2048), i.e. ~2.4 GB per MoE layer at
# T = 32K tokens (S = 262144 rows). Recompute mode drops all three and
# rebuilds them in backward by re-running F1 -> SW -> F2 (deterministic, so
# gradients are bit-identical).
#
# Threshold calibration (GB200, North-Mini geometry, fused kernels; measured
# with the standalone experts microbench, 30 timed iters after warmup):
#   S = 65536  (T = 8192):  fwd+bwd 3.58 ms -> 4.49 ms (+0.92 ms, +25.6%),
#                           saved state held between fwd and bwd 0.75 -> 0.03 GB
#   S = 262144 (T = 32768): fwd+bwd 11.47 ms -> 14.58 ms (+3.11 ms, +27.1%),
#                           saved state held between fwd and bwd 2.56 -> 0.14 GB
# The relative cost is flat in S (recompute re-runs exactly the forward GEMMs,
# ~0.85x of one forward), so there is no S where recompute costs <10% of the
# MoE *experts block* itself. But the experts block is only ~25-30% of a full
# North-Mini training step at long sequence (attention dominates; measured
# end-to-end tax of forcing recompute on the 8L model, batch 1: +3.7% step
# time at seq 16K (322 -> 334 ms) and +2.2% at seq 32K (964 -> 985 ms) — see
# tests/benchmarks/e2e/north_mini_longseq.py), so end-to-end
# the tax sits well under the 10% budget at every S. The threshold is
# therefore picked on the memory side: below S = 131072 the three buffers are
# < 1.2 GB/layer (< 60 GB across the full 48-MoE-layer model) and saving is
# not what decides whether the run fits, while at S >= 131072 (T >= 16K tokens
# at top-8) they grow past 1.2 GB/layer and become THE long-sequence blocker.
_RECOMPUTE_AUTO_THRESHOLD = 131072  # S = num_tokens * top_k

# Module-level policy set via bastile.apply(moe_recompute=...): True / False /
# "auto" (default). Per-call `recompute=` on moe_experts() overrides it.
_recompute_policy: bool | str = "auto"


def set_recompute_policy(policy: bool | str) -> None:
    """Set the module-level recompute policy: True, False, or "auto"."""
    if policy not in (True, False, "auto"):
        raise ValueError(f'moe_recompute must be True, False, or "auto", got {policy!r}')
    global _recompute_policy
    _recompute_policy = policy


def get_recompute_policy() -> bool | str:
    return _recompute_policy


def _resolve_recompute(recompute: bool | None, s: int) -> bool:
    if recompute is not None:
        return bool(recompute)
    if _recompute_policy == "auto":
        return s >= _RECOMPUTE_AUTO_THRESHOLD
    return bool(_recompute_policy)


def _forward_gemms(
    hidden_c: Tensor,
    row_src: Tensor,
    offsets_padded_full: Tensor,
    gate_up_proj: Tensor,
    down_proj: Tensor,
    *,
    s: int,
    s_pad: int,
    tile_m: int,
    num_experts: int,
    hidden_dim: int,
    inter_dim: int,
    swiglu_limit: float | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run F1 (gather gate_up GEMM) -> SW (SwiGLU fwd) -> F2 (down GEMM).

    Shared by forward and by the recompute path in backward. Every kernel is
    deterministic and the autotune choice is cached per shape bucket, so a
    second invocation on the same inputs rebuilds bit-identical buffers.
    ``swiglu_limit`` enables the clamped SwiGLU (DeepSeek-V4); the recompute
    replay passes the same limit, so the rebuilt buffers stay bit-identical.
    """
    device = hidden_c.device
    wdtype = gate_up_proj.dtype
    tile_e = next_power_of_2(num_experts)

    gateup = torch.empty(s_pad, 2 * inter_dim, device=device, dtype=wdtype)
    inter = torch.empty(s_pad, inter_dim, device=device, dtype=wdtype)
    down_out = torch.empty(s_pad, hidden_dim, device=device, dtype=wdtype)

    m_tiles = s_pad // tile_m
    stream = torch.cuda.current_stream()
    shape_key = f"s{pow2_bucket(s)}_m{tile_m}"

    # TILE_M is fixed by the routing plan's padded layout, so only the K
    # depth and the L2 swizzle group are searched. First candidate is the
    # measured GB200 default and the fallback on any timing failure.
    f1_n = _cdiv(2 * inter_dim, 2 * _F1_TN)

    def _run_f1(cfg):
        ct.launch(
            stream,
            (m_tiles * f1_n,),
            _f1_gateup,
            (
                hidden_c,
                row_src,
                offsets_padded_full,
                gate_up_proj,
                gateup,
                hidden_dim,
                tile_m,
                _F1_TN,
                cfg["tk"],
                tile_e,
                num_experts,
                f1_n,
                cfg["gm"],
            ),
        )

    _run_f1(autotune("moe_f1_gateup", shape_key, _F1_CANDIDATES, _run_f1))
    has_limit = int(swiglu_limit is not None)
    limit = float(swiglu_limit) if swiglu_limit is not None else 0.0
    ct.launch(
        stream,
        (s_pad // _SWI_TM, inter_dim // _SWI_TN),
        _swiglu_fwd,
        (gateup, inter, inter_dim // _SWI_TN, _SWI_TM, _SWI_TN, has_limit, limit),
    )
    f2_n = _cdiv(hidden_dim, 2 * _F2_TN)

    def _run_f2(cfg):
        ct.launch(
            stream,
            (m_tiles * f2_n,),
            _f2_down,
            (
                inter,
                row_src,
                offsets_padded_full,
                down_proj,
                down_out,
                inter_dim,
                tile_m,
                _F2_TN,
                cfg["tk"],
                tile_e,
                num_experts,
                f2_n,
                cfg["gm"],
            ),
        )

    _run_f2(autotune("moe_f2_down", shape_key, _F2_CANDIDATES, _run_f2))
    return gateup, inter, down_out


class MoEExpertsFunction(torch.autograd.Function):
    """Fused MoE experts: numerically matches ``grouped_mm_experts_forward``."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: Tensor,
        top_k_index: Tensor,
        top_k_weights: Tensor,
        gate_up_proj: Tensor,
        down_proj: Tensor,
        num_experts: int,
        recompute: bool = False,
        swiglu_limit: float | None = None,
    ) -> Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        top_k = top_k_index.size(-1)
        s = num_tokens * top_k
        inter_dim = down_proj.shape[2]
        device = hidden_states.device

        tile_m = _pick_tile_m(s)
        plan = build_routing(top_k_index, num_experts, tile_m=tile_m)
        s_pad = plan.s_pad

        hidden_c = hidden_states.contiguous()
        weights_flat = top_k_weights.reshape(-1).contiguous()

        gateup, inter, down_out = _forward_gemms(
            hidden_c,
            plan.row_src,
            plan.offsets_padded_full,
            gate_up_proj,
            down_proj,
            s=s,
            s_pad=s_pad,
            tile_m=tile_m,
            num_experts=num_experts,
            hidden_dim=hidden_dim,
            inter_dim=inter_dim,
            swiglu_limit=swiglu_limit,
        )

        out = torch.empty(num_tokens, hidden_dim, device=device, dtype=hidden_states.dtype)
        stream = torch.cuda.current_stream()
        ct.launch(
            stream,
            (_cdiv(num_tokens, _COMB_T), _cdiv(hidden_dim, _COMB_H)),
            _r1_combine,
            (down_out, plan.inv_perm, weights_flat, out, num_tokens, top_k, _COMB_T, _COMB_H),
        )

        saved = [
            hidden_c,
            weights_flat,
            gate_up_proj,
            down_proj,
            plan.row_src,
            plan.perm,
            plan.inv_perm,
            plan.offsets_padded,
            plan.offsets_padded_full,
        ]
        if not recompute:
            # gateup + inter + down_out are (s_pad, 2I) + (s_pad, I) +
            # (s_pad, H) bf16 — by far the largest saved state. Recompute mode
            # drops them here and rebuilds them in backward via _forward_gemms
            # (deterministic kernels -> bit-identical gradients).
            saved += [gateup, inter, down_out]
        ctx.save_for_backward(*saved)
        ctx.recompute = recompute
        ctx.swiglu_limit = swiglu_limit
        ctx.dims = (num_tokens, top_k, hidden_dim, inter_dim, num_experts, tile_m, s_pad)
        ctx.weights_dtype = top_k_weights.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (
            hidden_c,
            weights_flat,
            gate_up_proj,
            down_proj,
            row_src,
            perm,
            inv_perm,
            offsets_padded,
            offsets_padded_full,
            *acts,
        ) = ctx.saved_tensors
        num_tokens, top_k, hidden_dim, inter_dim, num_experts, tile_m, s_pad = ctx.dims
        s = num_tokens * top_k
        swiglu_limit = ctx.swiglu_limit

        if ctx.recompute:
            # Rebuild the forward activations from the saved routing plan.
            # F1 -> SW -> F2 are deterministic (fixed-order reductions, cached
            # autotune configs), so these buffers — and hence every gradient
            # below — are bit-identical to the non-recompute path.
            gateup, inter, down_out = _forward_gemms(
                hidden_c,
                row_src,
                offsets_padded_full,
                gate_up_proj,
                down_proj,
                s=s,
                s_pad=s_pad,
                tile_m=tile_m,
                num_experts=num_experts,
                hidden_dim=hidden_dim,
                inter_dim=inter_dim,
                swiglu_limit=swiglu_limit,
            )
        else:
            gateup, inter, down_out = acts
        device = grad_out.device
        wdtype = gate_up_proj.dtype
        tile_e = next_power_of_2(num_experts)

        grad_out_c = grad_out.contiguous()
        if grad_out_c.dtype != wdtype:
            grad_out_c = grad_out_c.to(wdtype)

        d_down_out = torch.empty(s_pad, hidden_dim, device=device, dtype=wdtype)
        x_sorted = torch.empty(s_pad, hidden_dim, device=device, dtype=wdtype)
        dw_router_flat = torch.zeros(s, device=device, dtype=torch.float32)
        d_inter = torch.empty(s_pad, inter_dim, device=device, dtype=wdtype)
        d_gateup = torch.empty(s_pad, 2 * inter_dim, device=device, dtype=wdtype)
        d_x_sorted = torch.empty(s_pad, hidden_dim, device=device, dtype=wdtype)
        d_hidden = torch.empty(num_tokens, hidden_dim, device=device, dtype=hidden_c.dtype)

        m_tiles = s_pad // tile_m
        stream = torch.cuda.current_stream()
        ct.launch(
            stream,
            (m_tiles, hidden_dim // _B0_H),
            _b0_scatter_rows,
            (grad_out_c, hidden_c, row_src, perm, weights_flat, d_down_out, x_sorted, tile_m, _B0_H),
        )
        ct.launch(
            stream,
            (_cdiv(num_tokens, _DOT_T), top_k),
            _b0_router_dot,
            (grad_out_c, down_out, inv_perm, dw_router_flat, hidden_dim, top_k, _DOT_T, _DOT_H),
        )
        shape_key = f"s{pow2_bucket(s)}_m{tile_m}"
        b2_n = inter_dim // (2 * _B2_TN)

        def _run_b2(cfg):
            ct.launch(
                stream,
                (m_tiles * b2_n,),
                _b2_down_dgrad,
                (
                    d_down_out,
                    row_src,
                    offsets_padded_full,
                    down_proj,
                    d_inter,
                    hidden_dim,
                    tile_m,
                    _B2_TN,
                    cfg["tk"],
                    tile_e,
                    num_experts,
                    b2_n,
                    cfg["gm"],
                ),
            )

        _run_b2(autotune("moe_b2_down_dgrad", shape_key, _B2_CANDIDATES, _run_b2))
        has_limit = int(swiglu_limit is not None)
        limit = float(swiglu_limit) if swiglu_limit is not None else 0.0
        ct.launch(
            stream,
            (s_pad // _SWI_TM, 2 * (inter_dim // _SWI_TN)),
            _swiglu_bwd,
            (d_inter, gateup, d_gateup, inter_dim // _SWI_TN, _SWI_TM, _SWI_TN, has_limit, limit),
        )
        b3_n = _cdiv(hidden_dim, 2 * _B3_TN)

        def _run_b3(cfg):
            ct.launch(
                stream,
                (m_tiles * b3_n,),
                _b3_up_dgrad,
                (
                    d_gateup,
                    row_src,
                    offsets_padded_full,
                    gate_up_proj,
                    d_x_sorted,
                    2 * inter_dim,
                    tile_m,
                    _B3_TN,
                    cfg["tk"],
                    tile_e,
                    num_experts,
                    b3_n,
                    cfg["gm"],
                ),
            )

        _run_b3(autotune("moe_b3_up_dgrad", shape_key, _B3_CANDIDATES, _run_b3))
        ct.launch(
            stream,
            (_cdiv(num_tokens, _COMB_T), _cdiv(hidden_dim, _COMB_H)),
            _r2_combine_dx,
            (d_x_sorted, inv_perm, d_hidden, num_tokens, top_k, _COMB_T, _COMB_H),
        )

        # Grouped weight gradients (2Dx2D -> 3D mode): per group g,
        # result[g] = a[:, start:end] @ b[start:end, :]. Holes and the ghost
        # tail are exact zero rows in every operand, so padding adds nothing.
        # dW_gu = d_gateup^T @ x_sorted -> (E, 2I, H); dW_dn = d_down_out^T @ inter -> (E, H, I).
        d_gate_up_proj = torch.nn.functional.grouped_mm(d_gateup.t(), x_sorted, offs=offsets_padded)
        d_down_proj = torch.nn.functional.grouped_mm(d_down_out.t(), inter, offs=offsets_padded)

        d_top_k_weights = dw_router_flat.view(num_tokens, top_k).to(ctx.weights_dtype)
        return d_hidden, None, d_top_k_weights, d_gate_up_proj, d_down_proj, None, None, None


def moe_experts(
    hidden_states: Tensor,
    top_k_index: Tensor,
    top_k_weights: Tensor,
    gate_up_proj: Tensor,
    down_proj: Tensor,
    num_experts: int,
    recompute: bool | None = None,
    swiglu_limit: float | None = None,
) -> Tensor:
    """Fused MoE expert block: y[t] = sum_j w[t,j] * SwiGLU-MLP_{e(t,j)}(x[t]).

    Drop-in numerical match for the upstream ``grouped_mm`` experts path,
    including EP-sentinel semantics (expert ids >= num_experts contribute
    exactly zero and receive zero routing-weight gradient).

    Args:
        hidden_states: (num_tokens, hidden_dim).
        top_k_index: (num_tokens, top_k) integer expert ids.
        top_k_weights: (num_tokens, top_k) routing weights (already activated).
        gate_up_proj: (num_experts, 2 * inter_dim, hidden_dim), non-transposed.
        down_proj: (num_experts, hidden_dim, inter_dim), non-transposed.
        num_experts: number of local experts.
        recompute: drop the large forward activations (gateup / inter /
            down_out) and rebuild them in backward. Gradients are bit-identical
            (all kernels are deterministic); costs roughly one extra forward's
            GEMM time in backward. None (default) defers to the module policy
            set via ``set_recompute_policy`` / ``bastile.apply(moe_recompute=...)``.
        swiglu_limit: clamp bound of DeepSeek-V4's clamped SwiGLU
            (``gate.clamp(max=limit)``, ``up.clamp(-limit, limit)`` before
            ``silu(gate) * up``). ``None`` (default) keeps the plain SwiGLU and
            generates the exact pre-existing kernel code. The backward matches
            torch.clamp autograd semantics exactly (gradient passes at the
            boundary, zero strictly beyond it).
    """
    resolved = _resolve_recompute(recompute, hidden_states.shape[0] * top_k_index.size(-1))
    return MoEExpertsFunction.apply(
        hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, num_experts, resolved, swiglu_limit
    )
