"""CuTile DeepSeek-V4 Compressed Sparse Attention (CSA) — forward kernel.

Kernel B of docs/dsv4_sparse_attention_design.md. Replaces the eager attention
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
        s = ct.where(ct.broadcast_to(ct.reshape(valid, (1, BLOCK_W)), (H, BLOCK_W)), s, ct.full((H, BLOCK_W), _NEG_INF, dtype=ct.float32))

        m_new = ct.maximum(m_i, ct.max(s, axis=1))
        m_safe = ct.where(ct.equal(m_new, ct.full((H,), _NEG_INF, dtype=ct.float32)), ct.zeros((H,), dtype=ct.float32), m_new)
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
        safe = ct.where(valid, ct.add(rows, ct.full((BLOCK_G,), b * T_C, dtype=ct.int32)), ct.zeros((BLOCK_G,), dtype=ct.int32))
        k = ct.gather(comp, (ct.reshape(safe, (BLOCK_G, 1)), col), check_bounds=True, padding_value=0.0)

        s = ct.mma(qt, ct.transpose(k), ct.zeros((H, BLOCK_G), dtype=ct.float32))
        s = ct.mul(s, log2e_scale)
        s = ct.where(ct.broadcast_to(ct.reshape(valid, (1, BLOCK_G)), (H, BLOCK_G)), s, ct.full((H, BLOCK_G), _NEG_INF, dtype=ct.float32))

        m_new = ct.maximum(m_i, ct.max(s, axis=1))
        m_safe = ct.where(ct.equal(m_new, ct.full((H,), _NEG_INF, dtype=ct.float32)), ct.zeros((H,), dtype=ct.float32), m_new)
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

    out = ct.mul(acc, ct.truediv(ct.full((H, 1), 1.0, dtype=ct.float32), ct.reshape(l_i, (H, 1)), rounding_mode=ct.RoundingMode.APPROX, flush_to_zero=True))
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
            q, kv, comp2d, idx, sinks_f32, o, lse,
            float(scaling * _LOG2E), T_c, window, topk, H, D,
            block_w, block_g, num_w_tiles,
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
