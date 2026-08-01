"""CuTile DeepSeek-V4 Compressed Sparse Attention (CSA) — forward + backward.

Kernels B and C of docs/dsv4_sparse_attention_design.md (forward here; the
backward lives in the "Stage 2" section below and is wrapped together with the
forward by the ``csa_attention`` autograd op). Replaces the eager attention
core of a `compressed_sparse_attention` layer in HF's ``modeling_deepseek_v4``,
which materializes dense ``[B, 64, S, S + T_c]`` logits/probs (~10.6 GB bf16 at
S=8192) even though each query only sees:

  1. a sliding raw-KV window of ``sliding_window`` (128) keys,
  2. up to ``index_topk`` (512) gathered compressed entries (of T_c = S/4),
     indices shared by all 64 heads, ``-1`` sentinels in the (suffix of the)
     pick list for early queries with fewer ready entries,
  3. one per-head learnable sink logit (denominator only — eager cats the sink
     column into softmax and drops it before PV).

Chosen patch boundary
---------------------
``csa_attention_forward`` slots in at the ``attention_interface(...)`` call in
``DeepseekV4Attention.forward``, *before* the materialized-logits path exists:
it consumes the already-roped ``q`` ``[B, H, S, D]`` and raw ``kv`` ``[B, 1, S,
D]`` (K == V, single MQA head), the compressor's ``compressed_kv`` ``[B, 1,
T_c, D]``, and the indexer's raw ``top_k_indices`` ``[B, S, K]`` — i.e. the
tensors that exist *before* the compressor scatters ``block_bias`` and the
attention layer cats ``kv``/mask. A later patch therefore (a) makes the CSA
compressor return ``top_k_indices`` alongside ``compressed_kv`` instead of the
dense ``block_bias``, and (b) swaps the eager call for this one; the returned
``o`` is bit-layout-identical to eager's ``attn_output`` (``[B, S, H, D]``,
pre out-RoPE / o-proj). ``lse`` (base-2, sink included) is saved for the
Stage-2 backward.

Mask semantics matched exactly (HF sliding-window causal + CSA block_bias):
raw key ``s`` visible to query ``t`` iff ``t - window < s <= t``; compressed
entry visible iff it appears with a non-negative value in ``topk_idx[b, t]``
(the indexer already enforces ``e < (t+1)//compress_rate``, and ``torch.topk``
gives duplicate-free rows, so a plain gather over the pick list reproduces the
scatter-built bias without materializing it).

Kernel recipe (project FMHA norms): one program per (query token, batch) —
grid ``(S, B)``; all ``H`` heads ride the MMA M axis sharing each gathered
``[BLOCK, D]`` K tile; ONE online softmax across the three segments with fp32
``(m, l, acc)`` state in base-2 (logits pre-scaled by ``scaling * log2(e)``,
``exp2`` fast-math); the gather loop is bounded by the per-row valid count
(sentinels are a suffix of every topk row); NaN-guarded max updates for fully
masked tiles; ``allow_tma=False`` on the one-shot stores; no float atomics —
bit-deterministic run to run.

Compile-time note (tileiras / CUDA 13.x, sm_100): a gathered K tile of
(128, 512) feeding the online-softmax chain sends ``tileiras`` into a
pathological blowup (>10 min, then often SIGSEGV) regardless of opt_level
(3/2/1), loop style (static or runtime-bounded), or H (64 and 16 both
reproduce) — bisected to the gather x softmax-chain combination specifically:
dense-load tiles of the same (128, 512) shape with the identical softmax
chain compile in ~10 s, and (128, 512) gather + mma without the chain in
~11 s. (32, 512) gather tiles SIGSEGV immediately. (64, 512) compiles in
~25 s, hence ``block_g=64``; ``block_w=64`` is a measured perf choice (see
below), not a compile constraint (128 also compiles).

Perf state (GB200, S=8192 Flash geometry, B=1): 33.2 ms fwd vs 100.1 ms
bf16 eager (3.0x) at 63x less peak memory. ncu on the (bw=128) variant:
131 KB static shared mem -> 1 CTA/SM, 6.3% warps active — latency-bound on
the per-program serial gather->mma->softmax chain; bw=64 halves the window
staging and bought 7-27%. Known headroom for a later tuning pass: split the
gather segment across 2+ CTAs with a deterministic second-stage merge, or
pre-gather K per query into a staged scratch (design doc §6.3 escape hatch);
occupancy=2 and latency=10 hints measured neutral/negative.
"""

import cuda.tile as ct
import torch
from torch import Tensor

from .utils import next_power_of_2

ConstInt = ct.Constant[int]
ConstFloat = ct.Constant[float]
PAD_ZERO = ct.PaddingMode.ZERO
_LOG2E = 1.4426950408889634
_NEG_INF = float("-inf")
# dKV pass-B segment-sum tiles: ROWS staged rows folded per iteration over a
# COLS-wide output slice (bandwidth-bound streaming; grid = entries x D/COLS).
_DKV_SUM_ROWS = 64
_DKV_SUM_COLS = 128


@ct.kernel
def _csa_fwd(
    q,  # (B, H, S, D) bf16, roped
    kv,  # (B, S, D) bf16, roped raw KV (K == V)
    comp,  # (B * T_c, D) bf16 compressed KV, batches stacked
    topk_idx,  # (B, S, K) int32, -1 sentinels form a suffix of each row
    sinks,  # (H,) fp32 per-head sink logits
    o,  # (B, S, H, D) bf16 out
    lse,  # (B, S, H) fp32 out, base-2 logsumexp (sink included)
    SCALE_LOG2E: ConstFloat,  # scaling * log2(e)
    T_C: ConstInt,
    WINDOW: ConstInt,
    TOPK: ConstInt,
    H: ConstInt,
    D: ConstInt,
    BLOCK_W: ConstInt,  # raw-window K tile rows
    BLOCK_G: ConstInt,  # gathered K tile rows
    NUM_W_TILES: ConstInt,  # cdiv(WINDOW, BLOCK_W) + 1 (window straddles tiles)
):
    t = ct.bid(0)
    b = ct.bid(1)

    qt = ct.reshape(ct.load(q, index=(b, 0, t, 0), shape=(1, H, 1, D), padding_mode=PAD_ZERO), (H, D))

    m_i = ct.full((H,), _NEG_INF, dtype=ct.float32)
    l_i = ct.zeros((H,), dtype=ct.float32)
    acc = ct.zeros((H, D), dtype=ct.float32)
    log2e_scale = ct.full((H, 1), SCALE_LOG2E, dtype=ct.float32)

    # ---- segment 1: sliding raw window [t - WINDOW + 1, t] ------------------
    # Static tile loop over the (at most NUM_W_TILES) BLOCK_W-aligned tiles the
    # window can straddle; leading tiles that fall before the sequence start
    # are clamped to tile 0 and fully masked out (contributing exact zeros).
    last_blk = t // BLOCK_W
    w_pos_base = ct.arange(BLOCK_W, dtype=ct.int32)
    for i in range(NUM_W_TILES):
        blk = last_blk - (NUM_W_TILES - 1) + i
        blk_c = max(blk, 0)
        k = ct.reshape(ct.load(kv, index=(b, blk_c, 0), shape=(1, BLOCK_W, D), padding_mode=PAD_ZERO), (BLOCK_W, D))
        pos = ct.add(w_pos_base, ct.full((BLOCK_W,), blk_c * BLOCK_W, dtype=ct.int32))
        lo = ct.full((BLOCK_W,), t - WINDOW, dtype=ct.int32)  # valid iff pos > t - WINDOW
        hi = ct.full((BLOCK_W,), t if blk >= 0 else -1, dtype=ct.int32)  # blk < 0 -> all masked
        valid = ct.where(ct.greater(pos, lo), ct.less_equal(pos, hi), ct.zeros((BLOCK_W,), dtype=ct.bool_))

        s = ct.mma(qt, ct.transpose(k), ct.zeros((H, BLOCK_W), dtype=ct.float32))
        s = ct.mul(s, log2e_scale)
        s = ct.where(
            ct.broadcast_to(ct.reshape(valid, (1, BLOCK_W)), (H, BLOCK_W)),
            s,
            ct.full((H, BLOCK_W), _NEG_INF, dtype=ct.float32),
        )

        m_new = ct.maximum(m_i, ct.max(s, axis=1))
        m_safe = ct.where(
            ct.equal(m_new, ct.full((H,), _NEG_INF, dtype=ct.float32)), ct.zeros((H,), dtype=ct.float32), m_new
        )
        alpha = ct.exp2(ct.sub(m_i, m_safe), flush_to_zero=True)
        p = ct.exp2(ct.sub(s, ct.reshape(m_safe, (H, 1))), flush_to_zero=True)
        l_i = ct.add(ct.mul(l_i, alpha), ct.sum(p, axis=1))
        acc = ct.mul(acc, ct.reshape(alpha, (H, 1)))
        acc = ct.mma(ct.astype(p, ct.bfloat16), k, acc)
        m_i = m_new

    # ---- segment 2: gathered top-k compressed entries -----------------------
    # Sentinels (-1) are a suffix of each pick row (torch.topk on -inf-masked
    # scores), so the loop is bounded by the valid count (design doc §4:
    # "valid-count loop bounding"; early queries have ≪ TOPK ready entries).
    all_idx = ct.reshape(ct.load(topk_idx, index=(b, t, 0), shape=(1, 1, TOPK), padding_mode=PAD_ZERO), (TOPK,))
    nvalid = ct.sum(ct.where(ct.greater_equal(all_idx, ct.zeros((TOPK,), dtype=ct.int32)), 1, 0), axis=0)
    nblocks = (nvalid.item() + BLOCK_G - 1) // BLOCK_G

    col = ct.reshape(ct.arange(D, dtype=ct.int32), (1, D))
    for g in range(nblocks):
        rows = ct.reshape(ct.load(topk_idx, index=(b, t, g), shape=(1, 1, BLOCK_G), padding_mode=PAD_ZERO), (BLOCK_G,))
        valid = ct.greater_equal(rows, ct.zeros((BLOCK_G,), dtype=ct.int32))
        safe = ct.where(
            valid, ct.add(rows, ct.full((BLOCK_G,), b * T_C, dtype=ct.int32)), ct.zeros((BLOCK_G,), dtype=ct.int32)
        )
        k = ct.gather(comp, (ct.reshape(safe, (BLOCK_G, 1)), col), check_bounds=True, padding_value=0.0)

        s = ct.mma(qt, ct.transpose(k), ct.zeros((H, BLOCK_G), dtype=ct.float32))
        s = ct.mul(s, log2e_scale)
        s = ct.where(
            ct.broadcast_to(ct.reshape(valid, (1, BLOCK_G)), (H, BLOCK_G)),
            s,
            ct.full((H, BLOCK_G), _NEG_INF, dtype=ct.float32),
        )

        m_new = ct.maximum(m_i, ct.max(s, axis=1))
        m_safe = ct.where(
            ct.equal(m_new, ct.full((H,), _NEG_INF, dtype=ct.float32)), ct.zeros((H,), dtype=ct.float32), m_new
        )
        alpha = ct.exp2(ct.sub(m_i, m_safe), flush_to_zero=True)
        p = ct.exp2(ct.sub(s, ct.reshape(m_safe, (H, 1))), flush_to_zero=True)
        l_i = ct.add(ct.mul(l_i, alpha), ct.sum(p, axis=1))
        acc = ct.mul(acc, ct.reshape(alpha, (H, 1)))
        acc = ct.mma(ct.astype(p, ct.bfloat16), k, acc)
        m_i = m_new

    # ---- segment 3: per-head sink (denominator only) ------------------------
    # Eager cats the raw sink logit into softmax and drops its column before
    # PV: numerically l += exp(sink - m); the max-shift is absorbed by the
    # online state (m is finite here: raw key s == t is always visible).
    sink = ct.astype(ct.load(sinks, index=(0,), shape=(H,), padding_mode=PAD_ZERO), ct.float32)
    l_i = ct.add(l_i, ct.exp2(ct.sub(ct.mul(sink, ct.full((H,), _LOG2E, dtype=ct.float32)), m_i), flush_to_zero=True))

    out = ct.mul(
        acc,
        ct.truediv(
            ct.full((H, 1), 1.0, dtype=ct.float32),
            ct.reshape(l_i, (H, 1)),
            rounding_mode=ct.RoundingMode.APPROX,
            flush_to_zero=True,
        ),
    )
    ct.store(o, index=(b, t, 0, 0), tile=ct.reshape(ct.astype(out, o.dtype), (1, 1, H, D)), allow_tma=False)
    ct.store(lse, index=(b, t, 0), tile=ct.reshape(ct.add(m_i, ct.log2(l_i)), (1, 1, H)), allow_tma=False)


def csa_attention_forward(
    q: Tensor,
    kv: Tensor,
    compressed_kv: Tensor,
    topk_idx: Tensor,
    sinks: Tensor,
    *,
    scaling: float | None = None,
    window: int = 128,
    block_w: int = 64,
    block_g: int = 64,
) -> tuple[Tensor, Tensor]:
    """Fused CSA attention forward.

    Args:
        q: ``[B, H, S, D]`` bf16 queries, already roped/normed (exactly what
            ``DeepseekV4Attention.forward`` passes to the attention interface).
        kv: ``[B, 1, S, D]`` (or ``[B, S, D]``) bf16 raw KV, roped; K == V.
        compressed_kv: ``[B, 1, T_c, D]`` (or ``[B, T_c, D]``) bf16 CSA
            compressor output.
        topk_idx: ``[B, S, K]`` integer indexer picks into the T_c axis, with
            ``-1`` sentinels for invalid picks (as returned by
            ``DeepseekV4Indexer``; sentinels are a suffix of each row).
        sinks: ``[H]`` per-head sink logits (``module.sinks``).
        scaling: logit scale; defaults to ``D ** -0.5`` like the module.
        window: sliding window length (``config.sliding_window``).

    Returns:
        ``o``: ``[B, S, H, D]`` bf16 — same value & layout as eager's
        ``attn_output`` (before the conjugate out-RoPE / o-proj).
        ``lse``: ``[B, S, H]`` fp32 base-2 logsumexp of the scaled logits
        (sink column included), saved for the Stage-2 backward.
    """
    if kv.dim() == 4:
        kv = kv.squeeze(1)
    if compressed_kv.dim() == 4:
        compressed_kv = compressed_kv.squeeze(1)
    B, H, S, D = q.shape
    T_c = compressed_kv.shape[1]
    topk = topk_idx.shape[-1]
    assert kv.shape == (B, S, D) and topk_idx.shape[:2] == (B, S)
    if scaling is None:
        scaling = D**-0.5

    q = q.contiguous()
    kv = kv.contiguous()
    comp2d = compressed_kv.reshape(B * T_c, D).contiguous()
    idx = topk_idx.to(torch.int32).contiguous()
    sinks_f32 = sinks.detach().to(torch.float32).contiguous()

    # Tile shapes must be powers of two; pad the pick lists with extra -1
    # sentinels (they stay a suffix, so the valid-count loop bound holds).
    topk_pad = next_power_of_2(max(topk, 1))
    if topk_pad != topk:
        idx = torch.nn.functional.pad(idx, (0, topk_pad - topk), value=-1)
    topk = topk_pad

    o = torch.empty(B, S, H, D, device=q.device, dtype=q.dtype)
    lse = torch.empty(B, S, H, device=q.device, dtype=torch.float32)

    block_g = min(block_g, topk)
    num_w_tiles = (window + block_w - 1) // block_w + 1
    ct.launch(
        torch.cuda.current_stream(),
        (S, B),
        _csa_fwd,
        (
            q,
            kv,
            comp2d,
            idx,
            sinks_f32,
            o,
            lse,
            float(scaling * _LOG2E),
            T_c,
            window,
            topk,
            H,
            D,
            block_w,
            block_g,
            num_w_tiles,
        ),
    )
    return o, lse


def eager_csa_reference(
    q: Tensor,
    kv: Tensor,
    compressed_kv: Tensor,
    topk_idx: Tensor,
    sinks: Tensor,
    *,
    scaling: float | None = None,
    window: int = 128,
    upcast: bool = True,
) -> Tensor:
    """Materialized-logits reference replicating HF eager CSA semantics.

    Rebuilds exactly what ``DeepseekV4Attention.forward`` +
    ``eager_attention_forward`` compute for a CSA layer: sliding-window causal
    mask over the raw segment, scatter-built block bias over the compressed
    segment, sink column cat'ed into softmax then dropped. ``upcast=True``
    runs the logits/softmax pipeline in fp32 (the accuracy bar the design doc
    tests against); ``upcast=False`` keeps eager's bf16 softmax for measuring
    the eager-vs-fp32 gap itself.
    """
    if kv.dim() == 3:
        kv = kv.unsqueeze(1)
    if compressed_kv.dim() == 3:
        compressed_kv = compressed_kv.unsqueeze(1)
    B, H, S, D = q.shape
    T_c = compressed_kv.shape[2]
    if scaling is None:
        scaling = D**-0.5
    device = q.device

    pos = torch.arange(S, device=device)
    raw_mask = torch.zeros(S, S, device=device)
    visible = (pos[None, :] <= pos[:, None]) & (pos[None, :] > pos[:, None] - window)
    raw_mask.masked_fill_(~visible, _NEG_INF)

    valid = topk_idx >= 0
    safe = torch.where(valid, topk_idx, torch.full_like(topk_idx, T_c))
    block_bias = torch.full((B, 1, S, T_c + 1), _NEG_INF, device=device)
    block_bias.scatter_(-1, safe.unsqueeze(1).long(), 0.0)
    mask = torch.cat([raw_mask.expand(B, 1, S, S), block_bias[..., :T_c]], dim=-1)

    keys = torch.cat([kv, compressed_kv], dim=2)  # (B, 1, S+T_c, D)
    if upcast:
        qf, kf, sf = q.float(), keys.float(), sinks.float()
    else:
        qf, kf, sf = q, keys, sinks.to(q.dtype)
    logits = torch.matmul(qf, kf.transpose(2, 3)) * scaling + mask.to(qf.dtype)
    combined = torch.cat([logits, sf.reshape(1, -1, 1, 1).expand(B, -1, S, -1)], dim=-1)
    combined = combined - combined.max(dim=-1, keepdim=True).values
    probs = torch.softmax(combined, dim=-1, dtype=combined.dtype)[..., :-1]
    out = torch.matmul(probs.to(kf.dtype), kf)
    return out.transpose(1, 2).contiguous().to(q.dtype)


# =============================================================================
# Stage 2: CSA backward (Kernel C of the design doc)
# =============================================================================
#
# Math (natural-log units; the kernels run it in base 2 against the saved
# base-2 ``lse``, sink included): with z_i = scaling * (q . k_i) over the
# window + gathered keys and z_sink = sink_h, p_i = exp(z_i) / Z where
# Z includes the sink, and o = sum_i p_i v_i (v == k, sink has no value):
#
#   Delta_th = rowsum(dO_th * O_th) = sum_i p_i (dO . v_i)
#   dq_th    = scaling * sum_i p_i (dO . v_i - Delta) k_i          (no sink term)
#   dkv_i    = dV_i + dK_i  (K == V, MQA: summed over all queries/heads hitting i)
#            = sum_{t,h} p_i dO_th  +  scaling * sum_{t,h} p_i (dO_th . v_i - Delta_th) q_th
#   dsink_h  = sum_{b,t} p_sink (0 - Delta_th),  p_sink = exp2(sink_h*log2(e) - lse)
#
# The raw-kv window segment is dense/banded (key s is seen exactly by queries
# t in [s, s + window)), so its dkv is a banded kernel over (key tile x query
# tile x head) with a single fp32 accumulator per key tile — one writer,
# deterministic. The gathered segment's dkv is irregular; the first cut
# (per-(m-tile, entry) rank-1 partials over an entry-major counting sort) was
# latency-bound at 6.25% occupancy and re-gathered each token's full [H, D]
# q/dO once per PAIR (~65 KB/pair, ~90% of the whole fwd+bwd wall time), so it
# was reworked into the design doc §6.3 staged two-pass form:
#
#   Pass A (fused into the dq kernel): per gathered tile the dq kernel already
#   holds p and ds = scale * p * (dO.k - Delta) for all H heads; two extra
#   transposed MMAs turn them into the tile's per-pair dKV contribution rows
#     contrib[j, :] = sum_h p[h, j] * dO_th + ds[h, j] * q_th   ([BLOCK_G, D])
#   — a real tensor-core shape (M = BLOCK_G pairs, K = H, N = D) — stored bf16
#   at the pair's PLAIN flat index (sequential tile store; one writer per
#   row). Staging cost: [B*S*topk, D] bf16 (4.3 GB at the S=8192 Flash
#   geometry) — traded for turning ~270 GB of per-pair re-gather traffic into
#   ~2x4.5 GB of streaming writes/reads. A/B'd at S=4096: scattering directly
#   to the sorted position instead was neutral on dq (the store is not its
#   limiter) but costs an extra inv_perm gather; fp32 staging was also
#   speed-neutral and 2x the memory (error margins stay 2-3x under the bars
#   with bf16).
#
#   Pass B (``_csa_bwd_dkv_entry_sum``): d_comp[e] = fixed-order (ascending
#   sorted position) fp32 sum over the entry's contiguous run of sorted
#   positions, gathering each pair's staged row through ``perm``; one program
#   per (entry, column tile) is the single writer of its output. The sort is
#   ``torch.argsort(stable=True)`` over entry ids (-1 sentinels remapped to
#   B * T_c so they sort past the last group and are never read): a stable
#   sort by entry id produces the BIT-IDENTICAL permutation to
#   ``moe.routing.build_routing``'s stable counting sort, but the latter's
#   scatter kernel at B * T_c bins measured 6.3 ms at S=4096 (design-doc risk
#   #2) vs ~0.3 ms for the cub radix path.
#
# No float atomics anywhere; every reduction has a fixed order, so all grads
# are bit-deterministic run to run. Never-picked entries have empty runs and
# get exactly-zero gradients.
#
# Measured (GB200, Flash geometry, B=1, fwd+bwd vs bf16 eager autograd):
# S=4096 56.7 -> 53.9 ms (1.1x), S=8192 190.7 -> 115.9 ms (1.6x); the first
# cut was 0.08-0.11x. Remaining limiter (ncu, S=4096): the dq(+pass A) kernel
# at ~34 ms — 131 KB static SMEM -> 1 CTA/SM, 6.25% occupancy, long-scoreboard
# stalls on the serial gather->mma chain (compute 7.8%, DRAM 21%); occupancy=2
# and latency=10 hints measured neutral, half-D contrib accumulators 1.8x
# worse. Next headroom is restructuring the per-token kernels (fwd + dq), not
# the dKV path.
#
# Tile-shape note: the dq kernel re-runs the forward's gathered-tile softmax
# recompute chain, so its gather tiles MUST stay at 64 rows (the (128, 512)
# tileiras blowup documented in the forward header applies here too).


@ct.kernel
def _csa_bwd_delta(
    o,  # (B, S, H, D) bf16
    do,  # (B, S, H, D) bf16
    delta,  # (B, S, H) fp32 out: rowsum(dO * O)
    H: ConstInt,
    D: ConstInt,
):
    t = ct.bid(0)
    b = ct.bid(1)
    ot = ct.astype(
        ct.reshape(ct.load(o, index=(b, t, 0, 0), shape=(1, 1, H, D), padding_mode=PAD_ZERO), (H, D)), ct.float32
    )
    dot = ct.astype(
        ct.reshape(ct.load(do, index=(b, t, 0, 0), shape=(1, 1, H, D), padding_mode=PAD_ZERO), (H, D)), ct.float32
    )
    d = ct.sum(ct.mul(ot, dot), axis=1)
    ct.store(delta, index=(b, t, 0), tile=ct.reshape(d, (1, 1, H)), allow_tma=False)


@ct.kernel
def _csa_bwd_dq(
    q,  # (B, H, S, D) bf16
    kv,  # (B, S, D) bf16
    comp,  # (B * T_c, D) bf16
    topk_idx,  # (B, S, K) int32 padded pick lists (-1 sentinel suffix)
    do,  # (B, S, H, D) bf16
    lse,  # (B, S, H) fp32 base-2, sink included
    delta,  # (B, S, H) fp32
    staged,  # (B * S * TOPK, D) bf16 out: per-pair dkv contribution rows, pair order
    dq,  # (B, H, S, D) bf16 out
    SCALE_LOG2E: ConstFloat,
    SCALE: ConstFloat,
    T_C: ConstInt,
    S: ConstInt,
    WINDOW: ConstInt,
    TOPK: ConstInt,
    H: ConstInt,
    D: ConstInt,
    BLOCK_W: ConstInt,
    BLOCK_G: ConstInt,
    NUM_W_TILES: ConstInt,
):
    """dq[t] = scaling * sum_keys p * (dO.k - Delta) * k — forward's exact loop
    structure with p recomputed from the saved LSE instead of online (m, l).

    Fused dKV pass A: the gathered-tile loop already holds p and ds for all H
    heads, so two extra transposed MMAs produce the tile's per-pair dKV
    contribution rows (p^T @ dO + ds^T @ q, [BLOCK_G, D] fp32), stored at the
    pair's PLAIN flat index (single writer per staging row; the entry-major
    permutation is applied by pass B's gather instead, keeping this
    latency-bound kernel's stores sequential)."""
    t = ct.bid(0)
    b = ct.bid(1)

    qt = ct.reshape(ct.load(q, index=(b, 0, t, 0), shape=(1, H, 1, D), padding_mode=PAD_ZERO), (H, D))
    dot = ct.reshape(ct.load(do, index=(b, t, 0, 0), shape=(1, 1, H, D), padding_mode=PAD_ZERO), (H, D))
    lse_t = ct.reshape(ct.load(lse, index=(b, t, 0), shape=(1, 1, H), padding_mode=PAD_ZERO), (H, 1))
    dl_t = ct.reshape(ct.load(delta, index=(b, t, 0), shape=(1, 1, H), padding_mode=PAD_ZERO), (H, 1))

    acc = ct.zeros((H, D), dtype=ct.float32)
    log2e_scale = ct.full((H, 1), SCALE_LOG2E, dtype=ct.float32)
    scale_t = ct.full((H, 1), SCALE, dtype=ct.float32)

    # ---- segment 1: sliding raw window (same tiling as the forward) ---------
    last_blk = t // BLOCK_W
    w_pos_base = ct.arange(BLOCK_W, dtype=ct.int32)
    for i in range(NUM_W_TILES):
        blk = last_blk - (NUM_W_TILES - 1) + i
        blk_c = max(blk, 0)
        k = ct.reshape(ct.load(kv, index=(b, blk_c, 0), shape=(1, BLOCK_W, D), padding_mode=PAD_ZERO), (BLOCK_W, D))
        pos = ct.add(w_pos_base, ct.full((BLOCK_W,), blk_c * BLOCK_W, dtype=ct.int32))
        lo = ct.full((BLOCK_W,), t - WINDOW, dtype=ct.int32)
        hi = ct.full((BLOCK_W,), t if blk >= 0 else -1, dtype=ct.int32)
        valid = ct.where(ct.greater(pos, lo), ct.less_equal(pos, hi), ct.zeros((BLOCK_W,), dtype=ct.bool_))
        valid_b = ct.broadcast_to(ct.reshape(valid, (1, BLOCK_W)), (H, BLOCK_W))

        kt = ct.transpose(k)
        s = ct.mma(qt, kt, ct.zeros((H, BLOCK_W), dtype=ct.float32))
        s = ct.mul(s, log2e_scale)
        s = ct.where(valid_b, s, ct.full((H, BLOCK_W), _NEG_INF, dtype=ct.float32))
        p = ct.exp2(ct.sub(s, lse_t), flush_to_zero=True)
        g = ct.mma(dot, kt, ct.zeros((H, BLOCK_W), dtype=ct.float32))
        ds = ct.mul(ct.mul(p, ct.sub(g, dl_t)), scale_t)
        acc = ct.mma(ct.astype(ds, ct.bfloat16), k, acc)

    # ---- segment 2: gathered top-k entries (64-row tiles — see header) ------
    all_idx = ct.reshape(ct.load(topk_idx, index=(b, t, 0), shape=(1, 1, TOPK), padding_mode=PAD_ZERO), (TOPK,))
    nvalid = ct.sum(ct.where(ct.greater_equal(all_idx, ct.zeros((TOPK,), dtype=ct.int32)), 1, 0), axis=0)
    nblocks = (nvalid.item() + BLOCK_G - 1) // BLOCK_G

    col = ct.reshape(ct.arange(D, dtype=ct.int32), (1, D))
    for gi in range(nblocks):
        rows = ct.reshape(ct.load(topk_idx, index=(b, t, gi), shape=(1, 1, BLOCK_G), padding_mode=PAD_ZERO), (BLOCK_G,))
        valid = ct.greater_equal(rows, ct.zeros((BLOCK_G,), dtype=ct.int32))
        safe = ct.where(
            valid, ct.add(rows, ct.full((BLOCK_G,), b * T_C, dtype=ct.int32)), ct.zeros((BLOCK_G,), dtype=ct.int32)
        )
        k = ct.gather(comp, (ct.reshape(safe, (BLOCK_G, 1)), col), check_bounds=True, padding_value=0.0)
        valid_b = ct.broadcast_to(ct.reshape(valid, (1, BLOCK_G)), (H, BLOCK_G))

        kt = ct.transpose(k)
        s = ct.mma(qt, kt, ct.zeros((H, BLOCK_G), dtype=ct.float32))
        s = ct.mul(s, log2e_scale)
        s = ct.where(valid_b, s, ct.full((H, BLOCK_G), _NEG_INF, dtype=ct.float32))
        p = ct.exp2(ct.sub(s, lse_t), flush_to_zero=True)
        g = ct.mma(dot, kt, ct.zeros((H, BLOCK_G), dtype=ct.float32))
        ds = ct.mul(ct.mul(p, ct.sub(g, dl_t)), scale_t)
        p16 = ct.astype(p, ct.bfloat16)
        ds16 = ct.astype(ds, ct.bfloat16)
        acc = ct.mma(ds16, k, acc)

        # dKV pass A: per-pair contribution rows for this tile's picks, stored
        # contiguously in plain pair order (a sequential tile store; pass B
        # applies the entry-major permutation on its bandwidth-bound side).
        # Invalid picks have p == ds == 0 and store exact-zero rows. A/B'd
        # alternatives at S=4096: scatter directly to the sorted position
        # (34.6 ms dq) and two half-D contrib accumulators + scatter (62.7 ms).
        contrib = ct.mma(ct.transpose(p16), dot, ct.zeros((BLOCK_G, D), dtype=ct.float32))
        contrib = ct.mma(ct.transpose(ds16), qt, contrib)
        ct.store(staged, index=((b * S + t) * (TOPK // BLOCK_G) + gi, 0), tile=ct.astype(contrib, staged.dtype))

    # The sink contributes to the denominator only (already inside lse) and
    # carries no key/value, so it adds nothing to dq.
    ct.store(dq, index=(b, 0, t, 0), tile=ct.reshape(ct.astype(acc, dq.dtype), (1, H, 1, D)), allow_tma=False)


@ct.kernel
def _csa_bwd_dkv_win(
    q,  # (B, H, S, D) bf16
    kv,  # (B, S_pad_bk rows valid to S, D) bf16
    do,  # (B, S, H, D) bf16
    lse,  # (B, S, H) fp32
    delta,  # (B, S, H) fp32
    d_kv,  # (HC, B, S_bk_pad, D) fp32 out head-chunk partials (rows >= S exact zeros)
    SCALE_LOG2E: ConstFloat,
    SCALE: ConstFloat,
    S: ConstInt,
    WINDOW: ConstInt,
    H_CHUNK: ConstInt,  # heads folded per program (H = HC * H_CHUNK)
    D: ConstInt,
    BK: ConstInt,  # key tile rows (== query tile rows)
    NQT: ConstInt,  # cdiv(BK + WINDOW - 1, BK): query tiles a key tile can see
):
    """Banded window dkv: key s receives from queries t in [s, s + window).

    One program owns a (BK-key tile, head chunk) and walks its (query tile x
    head) sub-band in a fixed order, accumulating dV + dK into a single fp32
    accumulator (K == V) — each partial row has exactly one writer, and the
    host merges the head-chunk partials in fixed ascending order
    (deterministic, no atomics). The head split exists because a key-tile-only
    grid is just S / BK programs (64 at S=4096) — starving the GPU.
    """
    sblk = ct.bid(0)
    b = ct.bid(1)
    hc = ct.bid(2)

    k = ct.reshape(ct.load(kv, index=(b, sblk, 0), shape=(1, BK, D), padding_mode=PAD_ZERO), (BK, D))
    kt = ct.transpose(k)
    pos_s = ct.reshape(ct.add(ct.arange(BK, dtype=ct.int32), ct.full((BK,), sblk * BK, dtype=ct.int32)), (1, BK))

    acc = ct.zeros((BK, D), dtype=ct.float32)
    for j in range(NQT):
        tq = sblk + j
        pos_t = ct.reshape(ct.add(ct.arange(BK, dtype=ct.int32), ct.full((BK,), tq * BK, dtype=ct.int32)), (BK, 1))
        pos_s_b = ct.broadcast_to(pos_s, (BK, BK))
        pos_t_b = ct.broadcast_to(pos_t, (BK, BK))
        valid = ct.less_equal(pos_s_b, pos_t_b)
        valid = ct.where(
            ct.greater(pos_s_b, ct.sub(pos_t_b, ct.full((BK, BK), WINDOW, dtype=ct.int32))),
            valid,
            ct.zeros((BK, BK), dtype=ct.bool_),
        )
        valid = ct.where(
            ct.less(pos_t_b, ct.full((BK, BK), S, dtype=ct.int32)), valid, ct.zeros((BK, BK), dtype=ct.bool_)
        )
        neg = ct.full((BK, BK), _NEG_INF, dtype=ct.float32)

        for hh in range(H_CHUNK):
            h = hc * H_CHUNK + hh
            qh = ct.reshape(ct.load(q, index=(b, h, tq, 0), shape=(1, 1, BK, D), padding_mode=PAD_ZERO), (BK, D))
            doh = ct.reshape(ct.load(do, index=(b, tq, h, 0), shape=(1, BK, 1, D), padding_mode=PAD_ZERO), (BK, D))
            lse_h = ct.reshape(ct.load(lse, index=(b, tq, h), shape=(1, BK, 1), padding_mode=PAD_ZERO), (BK, 1))
            dl_h = ct.reshape(ct.load(delta, index=(b, tq, h), shape=(1, BK, 1), padding_mode=PAD_ZERO), (BK, 1))

            s = ct.mma(qh, kt, ct.zeros((BK, BK), dtype=ct.float32))
            s = ct.mul(s, ct.full((BK, BK), SCALE_LOG2E, dtype=ct.float32))
            s = ct.where(valid, s, neg)
            p = ct.exp2(ct.sub(s, lse_h), flush_to_zero=True)
            g = ct.mma(doh, kt, ct.zeros((BK, BK), dtype=ct.float32))
            ds = ct.mul(ct.mul(p, ct.sub(g, dl_h)), ct.full((BK, BK), SCALE, dtype=ct.float32))
            # dV and dK share one accumulator: d(kv) = dV + dK falls out of K == V.
            acc = ct.mma(ct.transpose(ct.astype(p, ct.bfloat16)), doh, acc)
            acc = ct.mma(ct.transpose(ct.astype(ds, ct.bfloat16)), qh, acc)

    ct.store(d_kv, index=(hc, b, sblk, 0), tile=ct.reshape(acc, (1, 1, BK, D)), allow_tma=False)


@ct.kernel
def _csa_bwd_dkv_entry_sum(
    staged,  # (B * S * TOPK, D) bf16 per-pair dkv contribution rows, pair order
    perm,  # (n_pairs,) int32: entry-major sorted position -> flat pair index
    offsets,  # (NUM_ENTRIES,) int32 real inclusive group ends (compact layout)
    d_comp,  # (NUM_ENTRIES, D) bf16 out
    ROWS: ConstInt,  # staged rows folded per iteration
    COLS: ConstInt,  # output column tile
):
    """Fixed-order segment sum of one entry's contribution rows (pass B).

    One program per (entry, column tile) is the single writer of its output
    slice; the entry's pairs occupy the contiguous sorted-position run
    [offsets[e-1], offsets[e]) and are folded in ascending position order,
    gathering each pair's staged row through ``perm`` — deterministic, no
    atomics. Entries picked by no query have empty runs and get an
    exactly-zero gradient.
    """
    e = ct.bid(0)
    c = ct.bid(1)
    end = ct.sum(ct.load(offsets, index=(e,), shape=(1,), padding_mode=PAD_ZERO), axis=0).item()
    if e == 0:
        start = 0
    else:
        start = ct.sum(ct.load(offsets, index=(e - 1,), shape=(1,), padding_mode=PAD_ZERO), axis=0).item()

    cols = ct.reshape(ct.add(ct.arange(COLS, dtype=ct.int32), ct.full((COLS,), c * COLS, dtype=ct.int32)), (1, COLS))
    pos_base = ct.reshape(ct.arange(ROWS, dtype=ct.int32), (ROWS, 1))
    end_t = ct.full((ROWS, 1), end, dtype=ct.int32)
    neg = ct.full((ROWS, 1), -1, dtype=ct.int32)

    acc = ct.zeros((1, COLS), dtype=ct.float32)
    ntiles = (end - start + ROWS - 1) // ROWS
    for i in range(ntiles):
        pos = ct.add(pos_base, ct.full((ROWS, 1), start + i * ROWS, dtype=ct.int32))
        pos = ct.where(ct.less(pos, end_t), pos, neg)  # tail positions gather zeros
        rows = ct.astype(ct.gather(perm, (pos,), check_bounds=True, padding_value=-1), ct.int32)
        tile = ct.astype(ct.gather(staged, (rows, cols), check_bounds=True, padding_value=0.0), ct.float32)
        acc = ct.add(acc, ct.sum(tile, axis=0, keepdims=True))
    ct.store(d_comp, index=(e, c), tile=ct.astype(acc, d_comp.dtype), allow_tma=False)


def _csa_backward(
    grad_o: Tensor,
    q: Tensor,
    kv3: Tensor,
    comp3: Tensor,
    idx: Tensor,
    sinks: Tensor,
    o: Tensor,
    lse: Tensor,
    *,
    scaling: float,
    window: int,
    block_w: int,
    block_g: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Launch the full CSA backward. Returns (dq, d_kv3, d_comp3, d_sinks_f32).

    ``idx`` must be the SAME power-of-2-padded int32 pick list the forward
    kernel consumed (extra -1 sentinels are a suffix, so remapping -1 to the
    routing sentinel keeps pair counts exact).
    """
    B, H, S, D = q.shape
    T_c = comp3.shape[1]
    topk = idx.shape[-1]
    device = q.device
    scale_log2e = float(scaling * _LOG2E)

    grad_o = grad_o.contiguous()
    comp2d = comp3.reshape(B * T_c, D)
    stream = torch.cuda.current_stream()

    # Delta pre-pass: rowsum(dO * O) on the forward's [B, S, H, D] layout.
    delta = torch.empty(B, S, H, device=device, dtype=torch.float32)
    ct.launch(stream, (S, B), _csa_bwd_delta, (o, grad_o, delta, H, D))

    # Gathered dkv, pass A prep: sort the (query, picked-entry) pairs
    # entry-major. A stable sort by entry id yields BIT-IDENTICAL perm/offsets
    # to moe.routing.build_routing's stable counting sort, and torch's radix
    # argsort is deterministic — but build_routing at B * T_c bins runs its
    # scatter at (tile_s=8..16, tile_e=1024+) and measured 6.3 ms at S=4096
    # Flash vs ~0.3 ms here (design-doc risk #2 realized). The dq kernel
    # stores each pair's fp32 [D] contribution row at its plain flat index;
    # pass B gathers through ``perm``. Sentinel picks sort past the last
    # group's end and are never read (their rows are only written — as exact
    # zeros — when they share a 64-pick tile with valid picks; whole-sentinel
    # tail tiles are skipped by dq's valid-count bound).
    num_entries = B * T_c
    b_off = (torch.arange(B, device=device, dtype=torch.int32) * T_c).view(B, 1, 1)
    ids = torch.where(idx < 0, torch.full_like(idx, num_entries), idx + b_off)
    perm = torch.argsort(ids.reshape(-1), stable=True).to(torch.int32)
    offsets = torch.cumsum(torch.bincount(ids.reshape(-1), minlength=num_entries + 1)[:num_entries], 0).to(torch.int32)
    staged = torch.empty(B * S * topk, D, device=device, dtype=torch.bfloat16)

    # dQ (+ fused dkv pass A): one program per (query, batch).
    dq = torch.empty_like(q)
    block_g = min(block_g, topk)
    num_w_tiles = (window + block_w - 1) // block_w + 1
    ct.launch(
        stream,
        (S, B),
        _csa_bwd_dq,
        (
            q,
            kv3,
            comp2d,
            idx,
            grad_o,
            lse,
            delta,
            staged,
            dq,
            scale_log2e,
            float(scaling),
            T_c,
            S,
            window,
            topk,
            H,
            D,
            block_w,
            block_g,
            num_w_tiles,
        ),
    )

    # Window dkv: banded, one (key tile, head chunk) per program; fp32
    # head-chunk partials merged in fixed ascending order (torch.sum over a
    # leading dim is run-to-run deterministic). The buffer is allocated at a
    # tile multiple so the one-shot stores never clip.
    bk = block_w
    nqt = (bk + window - 1 + bk - 1) // bk
    s_bk = ((S + bk - 1) // bk) * bk
    h_chunk = 8 if H % 8 == 0 else H
    hc = H // h_chunk
    d_kv_part = torch.empty(hc, B, s_bk, D, device=device, dtype=torch.float32)
    ct.launch(
        stream,
        (s_bk // bk, B, hc),
        _csa_bwd_dkv_win,
        (q, kv3, grad_o, lse, delta, d_kv_part, scale_log2e, float(scaling), S, window, h_chunk, D, bk, nqt),
    )
    d_kv3 = d_kv_part.sum(dim=0).to(kv3.dtype)[:, :S]

    # Gathered dkv, pass B: fixed-order per-entry segment sum of the staged
    # contribution rows (single writer per output tile).
    d_comp2d = torch.empty(num_entries, D, device=device, dtype=comp3.dtype)
    sum_cols = min(_DKV_SUM_COLS, D)
    ct.launch(
        stream,
        (num_entries, D // sum_cols),
        _csa_bwd_dkv_entry_sum,
        (staged, perm, offsets, d_comp2d, _DKV_SUM_ROWS, sum_cols),
    )
    d_comp3 = d_comp2d.view(B, T_c, D)

    # Sink gradient: the sink sits in the denominator only, so
    # dsink_h = -sum_{b,t} p_sink * Delta with p_sink = exp2(sink*log2e - lse).
    # Plain torch reductions here are run-to-run deterministic.
    p_sink = torch.exp2(sinks.float().mul(_LOG2E).view(1, 1, H) - lse)
    d_sinks = -(p_sink * delta).sum(dim=(0, 1))

    return dq, d_kv3, d_comp3, d_sinks


class _CSAAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, compressed_kv, topk_idx, sinks, scaling, window, block_w, block_g):
        kv_dim = kv.dim()
        comp_dim = compressed_kv.dim()
        kv3 = (kv.squeeze(1) if kv_dim == 4 else kv).contiguous()
        comp3 = (compressed_kv.squeeze(1) if comp_dim == 4 else compressed_kv).contiguous()
        if scaling is None:
            scaling = q.shape[-1] ** -0.5

        # Pad the pick lists to a power of two HERE so forward and backward
        # consume the identical padded list (padding is a suffix of extra -1
        # sentinels; csa_attention_forward's own padding is then a no-op).
        idx = topk_idx.to(torch.int32).contiguous()
        topk_pad = next_power_of_2(max(idx.shape[-1], 1))
        if topk_pad != idx.shape[-1]:
            idx = torch.nn.functional.pad(idx, (0, topk_pad - idx.shape[-1]), value=-1)

        qc = q.contiguous()
        o, lse = csa_attention_forward(
            qc, kv3, comp3, idx, sinks, scaling=scaling, window=window, block_w=block_w, block_g=block_g
        )
        ctx.save_for_backward(qc, kv3, comp3, idx, sinks, o, lse)
        ctx.scaling = scaling
        ctx.window = window
        ctx.block_w = block_w
        ctx.block_g = block_g
        ctx.kv_dim = kv_dim
        ctx.comp_dim = comp_dim
        return o

    @staticmethod
    def backward(ctx, grad_o):
        q, kv3, comp3, idx, sinks, o, lse = ctx.saved_tensors
        dq, d_kv3, d_comp3, d_sinks = _csa_backward(
            grad_o,
            q,
            kv3,
            comp3,
            idx,
            sinks,
            o,
            lse,
            scaling=ctx.scaling,
            window=ctx.window,
            block_w=ctx.block_w,
            block_g=ctx.block_g,
        )
        d_kv = d_kv3.unsqueeze(1) if ctx.kv_dim == 4 else d_kv3
        d_comp = d_comp3.unsqueeze(1) if ctx.comp_dim == 4 else d_comp3
        return dq, d_kv, d_comp, None, d_sinks.to(sinks.dtype), None, None, None, None


def csa_attention(
    q: Tensor,
    kv: Tensor,
    compressed_kv: Tensor,
    topk_idx: Tensor,
    sinks: Tensor,
    *,
    scaling: float | None = None,
    window: int = 128,
    block_w: int = 64,
    block_g: int = 64,
) -> Tensor:
    """Differentiable fused CSA attention (forward Kernel B + backward Kernel C).

    Same contract as :func:`csa_attention_forward` (which this wraps), but
    returns only ``o`` ``[B, S, H, D]`` and is a ``torch.autograd.Function``:
    backward produces deterministic ``dq`` / ``d(kv)`` / ``d(compressed_kv)``
    / ``d(sinks)`` (``topk_idx`` is integer — no gradient, matching the
    model's structurally-detached indexer).
    """
    return _CSAAttentionFunction.apply(q, kv, compressed_kv, topk_idx, sinks, scaling, window, block_w, block_g)


# =============================================================================
# Stage 3: HF integration — DeepseekV4Attention patch class
# =============================================================================
#
# ``get_deepseek_v4_attention_patch_class`` builds (lazily, so importing
# bastile.ops does not pull in transformers) a drop-in subclass of
# ``DeepseekV4Attention`` that routes ``compressed_sparse_attention`` layers
# through the ``csa_attention`` autograd op at the patch boundary documented
# in the module header:
#
#   * the CSA compressor path is re-expressed to return ``top_k_indices`` +
#     ``compressed_kv`` instead of scatter-building the dense ``block_bias``
#     (``_csa_compress_with_indices`` mirrors the upstream no-cache branch of
#     ``DeepseekV4CSACompressor.forward`` on the stock compressor module — no
#     extra parameters, so init RNG parity with unpatched models holds);
#   * the indexer runs under ``torch.no_grad()``: it is structurally detached
#     (only its integer topk indices are consumed, block_bias was a scatter of
#     constants, and there is no auxiliary indexer loss — design doc §1.4), so
#     this is numerically identical and frees the [S, H_idx, T_c] fp32 score
#     activations that eager keeps alive for a backward that never reaches them;
#   * the eager ``attention_interface(...)`` call is replaced by
#     ``csa_attention(q, kv, compressed_kv, top_k_indices, sinks)`` whose
#     output is layout-identical to eager's ``attn_output`` ([B, S, H, D], pre
#     conjugate out-RoPE / o-proj) — the rest of the forward is upstream's;
#   * sliding_attention / heavily_compressed_attention layers, and any call
#     the kernel does not cover (cache present, non-bf16/non-CUDA, dropout
#     active in training, padding masks, output_attentions, S < compress_rate,
#     unsupported head geometry), fall back to the upstream eager forward.
#
# The model-level sliding-window causal mask is still built (HCA and sliding
# layers consume it); the fast path merely ignores it after checking it cannot
# carry padding (mask semantics are index arithmetic inside the kernel).

_deepseek_v4_attention_patch_class = None


def get_deepseek_v4_attention_patch_class():
    """CuTileDeepseekV4Attention — subclass of the upstream module (so
    ``_init_weights`` isinstance dispatch and state dicts keep working) whose
    forward runs the fused ``csa_attention`` op for CSA layers and falls back
    to the upstream eager path everywhere else."""
    global _deepseek_v4_attention_patch_class
    if _deepseek_v4_attention_patch_class is not None:
        return _deepseek_v4_attention_patch_class

    from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
        DeepseekV4Attention,
        apply_rotary_pos_emb,
    )

    def _csa_mask_is_padding_free(attention_mask, seq_len: int) -> bool:
        """True when the additive mask cannot carry padding.

        The (t, t) diagonal of a sliding-window causal mask is always visible,
        while HF's mask builders write ``-inf`` into a padded token's column at
        EVERY row, diagonal included — so a fully-zero diagonal implies the
        mask is the plain sliding-window causal mask the kernel reproduces by
        index arithmetic. The verdict is cached on the tensor because the model
        shares one mask object across all layers of a step.
        """
        if attention_mask is None:
            return True
        if not isinstance(attention_mask, Tensor) or attention_mask.dtype == torch.bool:
            return False  # additive float masks only
        if attention_mask.shape[-2] != seq_len or attention_mask.shape[-1] < seq_len:
            return False
        cached = getattr(attention_mask, "_bastile_csa_padding_free", None)
        if cached is None:
            diag = torch.arange(seq_len, device=attention_mask.device)
            cached = bool((attention_mask[..., diag, diag] == 0).all())
            attention_mask._bastile_csa_padding_free = cached
        return cached

    def _csa_compress_with_indices(compressor, hidden_states, q_residual, position_ids, layer_idx):
        """No-cache training-path replica of ``DeepseekV4CSACompressor.forward``
        that returns ``(compressed_kv, top_k_indices)`` instead of scatter-
        building the dense ``block_bias``, with the indexer under no_grad."""
        batch, seq_len, _ = hidden_states.shape
        ratio = compressor.compress_rate
        head_dim = compressor.head_dim
        kv = compressor.kv_proj(hidden_states)
        gate = compressor.gate_proj(hidden_states)
        usable = (seq_len // ratio) * ratio  # first_window_position == 0 (no cache)
        n_windows = usable // ratio
        chunk_kv = kv[:, :usable].view(batch, n_windows, ratio, -1)
        chunk_gate = gate[:, :usable].view(batch, n_windows, ratio, -1) + compressor.position_bias

        # Two-series Ca/Cb overlap layout, exactly as upstream: window 0's Ca
        # half stays zero-kv / -inf-gate (softmax weight 0) without a cache.
        new_kv = chunk_kv.new_zeros((batch, n_windows, 2 * ratio, head_dim))
        new_gate = chunk_gate.new_full((batch, n_windows, 2 * ratio, head_dim), float("-inf"))
        new_kv[:, :, ratio:] = chunk_kv[..., head_dim:]
        new_gate[:, :, ratio:] = chunk_gate[..., head_dim:]
        if n_windows > 1:
            new_kv[:, 1:, :ratio] = chunk_kv[:, :-1, :, :head_dim]
            new_gate[:, 1:, :ratio] = chunk_gate[:, :-1, :, :head_dim]

        compressed = compressor.kv_norm(
            (new_kv * new_gate.softmax(dim=2, dtype=torch.float32).to(new_kv.dtype)).sum(dim=2)
        )
        positions = torch.arange(n_windows, device=compressed.device) * ratio
        positions = positions.unsqueeze(0).expand(batch, -1)
        cos, sin = compressor.rotary_emb(compressed, position_ids=positions, layer_type=compressor.rope_layer_type)
        compressed = apply_rotary_pos_emb(compressed.unsqueeze(1), cos, sin).squeeze(1)
        compressed_kv = compressed.unsqueeze(1)  # [B, 1, T_c, D]

        # Structurally detached (integer picks only, no aux loss): no_grad
        # frees the indexer's [S, H_idx, T_c] fp32 scoring activations.
        with torch.no_grad():
            top_k_indices = compressor.indexer(hidden_states, q_residual, position_ids, None, layer_idx)
        return compressed_kv, top_k_indices

    class CuTileDeepseekV4Attention(DeepseekV4Attention):
        """DeepseekV4Attention with the CSA eager core swapped for csa_attention."""

        _csa_fast_path_hits = 0  # incremented per fused call; tests read/reset it

        def _csa_fast_path_ok(self, hidden_states, attention_mask, past_key_values, kwargs) -> bool:
            if self.layer_type != "compressed_sparse_attention" or self.compressor is None:
                return False  # HCA / sliding layers stay eager (kernel A is future work)
            if past_key_values is not None or kwargs.get("output_attentions"):
                return False
            if not hidden_states.is_cuda or hidden_states.dtype != torch.bfloat16:
                return False
            if self.training and self.attention_dropout:
                return False  # kernel implements dropout == 0 only
            seq_len = hidden_states.shape[1]
            if seq_len < self.compressor.compress_rate:
                return False  # no compressed entries yet
            d, h = self.head_dim, self.num_heads
            if d & (d - 1) or not (64 <= d <= 512) or h & (h - 1) or not (1 <= h <= 128):
                return False  # kernel-validated tile geometry only
            return _csa_mask_is_padding_free(attention_mask, seq_len)

        def forward(
            self,
            hidden_states,
            position_embeddings,
            position_ids,
            attention_mask,
            past_key_values=None,
            **kwargs,
        ):
            if not self._csa_fast_path_ok(hidden_states, attention_mask, past_key_values, kwargs):
                return super().forward(
                    hidden_states,
                    position_embeddings,
                    position_ids,
                    attention_mask,
                    past_key_values=past_key_values,
                    **kwargs,
                )
            CuTileDeepseekV4Attention._csa_fast_path_hits += 1

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            cos, sin = position_embeddings[self.rope_layer_type]

            q_residual = self.q_a_norm(self.q_a_proj(hidden_states))
            q = self.q_b_proj(q_residual).view(*hidden_shape).transpose(1, 2)
            q = self.q_b_norm(q)
            q = apply_rotary_pos_emb(q, cos, sin)

            kv = self.kv_norm(self.kv_proj(hidden_states)).view(*hidden_shape).transpose(1, 2)
            kv = apply_rotary_pos_emb(kv, cos, sin)

            compressed_kv, top_k_indices = _csa_compress_with_indices(
                self.compressor, hidden_states, q_residual, position_ids, self.layer_idx
            )

            # Fused window + gathered-topk + sink attention; output is layout-
            # identical to eager's attn_output ([B, S, H, D], pre out-RoPE).
            attn_output = csa_attention(
                q,
                kv,
                compressed_kv,
                top_k_indices,
                self.sinks,
                scaling=self.scaling,
                window=self.sliding_window,
            )

            attn_output = apply_rotary_pos_emb(attn_output.transpose(1, 2), cos, -sin).transpose(1, 2)
            grouped = attn_output.reshape(*input_shape, self.config.o_groups, -1)
            grouped = self.o_a_proj(grouped).flatten(2)
            return self.o_b_proj(grouped), None

    _deepseek_v4_attention_patch_class = CuTileDeepseekV4Attention
    return _deepseek_v4_attention_patch_class
