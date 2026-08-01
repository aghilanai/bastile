"""CuTile fused Manifold-Constrained Hyper-Connections (DeepSeek-V4 mHC).

DeepSeek-V4 keeps ``hc_mult`` (H) parallel residual streams in shape
``[B, S, H, D]``. Each decoder layer runs TWO HC sites (attn + mlp); each site
upstream:

1. flattens the streams to ``[B, S, H*D]`` **in fp32** (~512 MB materialized
   at S=8192, D=4096, H=4),
2. UnweightedRMSNorm over the flat ``H*D`` axis,
3. ``F.linear`` to ``(2+H)*H`` mix logits per token,
4. sigmoid (pre/post) + softmax and ``hc_sinkhorn_iters`` Sinkhorn
   row/column normalizations on the ``H x H`` comb matrix — dozens of
   separate tiny kernel launches on a ``[B, S, H, H]`` tensor,
5. collapses the streams with the ``pre`` weights,

and the decoder layer then combines ``(post, comb, sublayer_out, streams)``
into the next stream stack.

This module fuses each site into a handful of persistent CuTile kernels:

* ``_hc_fwd``: the mix half of a site. The flat-``H*D`` RMSNorm never
  materializes the fp32 flat tensor: since
  ``mix = fn @ (flat * rstd) = rstd * (fn @ flat)`` and ``rstd`` is a
  per-token scalar, one sweep accumulates the fp32 sum-of-squares *and* the
  ``(2+H)*H`` fp32 dot products, then applies ``rstd`` to the dots. Sigmoid,
  softmax and all Sinkhorn iterations then run entirely in registers on
  ``[TILE_M, H, H]`` tiles. Saves only the mix logits and ``rstd``.
* ``_hc_collapse_fwd``: re-streams the input to emit the pre-weighted
  collapse, recomputing ``pre`` from the saved logits. (This second sweep
  lived inside ``_hc_fwd`` originally; splitting it out costs one extra
  ~2 us launch per site and zero extra DRAM traffic — the fused kernel also
  made two sweeps over X — and sidesteps a tileiras pathology, see below.)
* ``_hc_bwd_sink`` / ``_hc_bwd_pre``: the token-parallel backward stage.
  ``_hc_bwd_sink`` recomputes the sigmoid/softmax/Sinkhorn chain forward from
  the saved logits (parking the tiny per-step ``H x H`` state in an
  L2-resident scratch) and reverse-modes through the Sinkhorn iterations —
  touching only a few hundred bytes per token. ``_hc_bwd_pre`` then reduces
  the incoming collapse gradient against the streams for ``d_pre``. Together
  they emit per-token linear-path coefficients plus per-CTA fp32 partials
  for ``d_base`` / ``d_scale``. (Two kernels, not one: see the compile-time
  strategy below.)
* ``_hc_bwd_cols``: column-parallel pass producing ``d_streams`` and
  deterministic per-CTA fp32 partials for ``d_fn`` (fixed-order host reduce,
  no float atomics — same pattern as rms_norm.py's dw).
* ``_hc_combine_fwd`` / ``_hc_combine_bwd``: the decoder layer's residual
  combine ``post[k] * sub + sum_j comb[j, k] * stream[j]`` in one pass over
  ``[B, S, H, D]`` (upstream: broadcast mul + H x H matmul + add).

Compile-time strategy (two independent tileiras pathologies to avoid):

1. Chunk counts (``NCH``/``NCD``), the Sinkhorn iteration count and
   ``1/(H*D)`` are **runtime** kernel arguments, not ``ct.Constant``s. An
   earlier revision baked them in as constants, which fully unrolled the
   chunk loops: tileiras was handed megabyte-scale straight-line bodies and
   went pathological — 30-150 s per specialization at the geometries the
   unit tests cover, and the ``HEAD=1, H=4`` variant (NMIXP=8 MMAs over 8
   unrolled chunks) never terminated (killed after 10+ CPU-min; a killed /
   OOM-killed tileiras surfaces as ``TileCompilerExecutionError: Return code
   -9``). Runtime bounds also mean one compile per ``(H, TILE_K, HEAD,
   SPLITX, dtype)`` covers every ``D`` and Sinkhorn count.
2. The mix MMAs and the collapse sweep live in **separate kernels**. With
   both in one kernel body, any specialization with ``NMIXP=32`` (H=4 mix:
   rolled (16,256)x(256,32) MMA loop followed by a second rolled sweep over
   X) compiles for 6+ minutes at -O3 (and no better at -O2); each half alone
   compiles in ~1-3 s. Isolated in scratch probes: pass A alone 0.8 s, pass
   A+B with NMIXP=8 3.2 s, pass A+B with NMIXP=32 pathological — the
   combination, not either half, is the trigger.

``DeepseekV4HyperHead`` (final stream collapse before the shared norm) is the
same computation with only the ``pre`` group and no Sinkhorn. It reuses the
exact same kernel binaries as the full site: the head's ``(H, H*D)`` fn /
``(H,)`` base / ``(1,)`` scale zero-pad up to the full ``(2+H)*H`` row layout
inside the tile loads, the (garbage, cheap) post/comb outputs are discarded,
and the backward feeds zero ``d_post`` / ``d_comb``, so every gradient that
flows is exactly the pre-group one. Param grads are sliced back to the head's
row count on the host. This costs negligible extra work at the single head
site and halves the number of kernel specializations to JIT.

Precision strategy: everything is fp32 like upstream (params are
``_keep_in_fp32_modules_strict``). The wide dot products use bf16 tensor-core
MMAs on a *multi-term bf16 decomposition* of the fp32 operands
(``w = hi + mid + lo``, each bf16, fp32 accumulate); bf16 activations pass
through exactly and fp32 activations are themselves decomposed, so the
result matches a true fp32 GEMM to ~1e-6 relative. Chunk partials are summed
in fp32 SIMT (chaining one MMA accumulator across many chunks measurably
loses precision on this toolchain). Every reduction has a fixed order, so
results are bit-identical across runs.
"""

import cuda.tile as ct
import torch

from .utils import get_sm_count

ConstInt = ct.Constant[int]
ConstFloat = ct.Constant[float]
PAD_ZERO = ct.PaddingMode.ZERO


def _sigmoid(z):
    """Accurate fp32 sigmoid (matches torch.sigmoid to ULP noise)."""
    return ct.truediv(1.0, ct.add(1.0, ct.exp(ct.negative(z))))


# ---------------------------------------------------------------------------
# Kernel HC1 forward, stage 1 (mix): sum-of-squares + mix dots + Sinkhorn.
#
# Buffer layout (MIX / A / DBP, width NMIXP = next_pow2(max((2+H)*H, 8))):
#   [pre 0:H | post H:2H | comb 2H:2H+H*H | zero-pad], matching fn's rows.
# ---------------------------------------------------------------------------
@ct.kernel(occupancy=1)
def _hc_fwd(
    X,  # (M, H*D) input streams (any float dtype)
    FN,  # ((2+H)*H, H*D) mix weights
    BASE,  # ((2+H)*H,)
    SCALE,  # (3,) or (1,) for HEAD
    POST,  # (M, H) fp32 out
    COMB,  # (M, H*H) fp32 out
    MIX,  # (M, NMIXP) fp32 saved mix logits
    RSTD,  # (M,) fp32 saved
    NCH,  # runtime: H*D // TILE_K
    ITERS,  # runtime: Sinkhorn iterations
    INV_HD,  # runtime: 1.0 / (H*D)
    TILE_M: ConstInt,
    TILE_K: ConstInt,
    H: ConstInt,
    NMIXP: ConstInt,
    RMS_EPS: ConstFloat,
    HC_EPS: ConstFloat,
    SPLITX: ConstInt,  # 1 when X is not bf16 and must be bf16-decomposed for the MMAs
):
    bid = ct.bid(0)
    nb = ct.num_blocks(0)
    M = X.shape[0]
    upper = (M + TILE_M - 1) // TILE_M
    HH = H * H

    bt = ct.astype(ct.load(BASE, index=(0,), shape=(NMIXP,), padding_mode=PAD_ZERO), ct.float32)
    st = ct.astype(ct.load(SCALE, index=(0,), shape=(4,), padding_mode=PAD_ZERO), ct.float32)
    b_post = ct.reshape(ct.extract(bt, (1,), (H,)), (1, H))
    if H == 4:
        b_comb = ct.reshape(ct.cat((ct.extract(bt, (1,), (8,)), ct.extract(bt, (2,), (8,))), axis=0), (1, H, H))
    else:  # H == 2
        b_comb = ct.reshape(ct.extract(bt, (1,), (4,)), (1, H, H))
    s1 = ct.reshape(ct.extract(st, (1,), (1,)), (1, 1))
    s2 = ct.reshape(ct.extract(st, (2,), (1,)), (1, 1, 1))

    for i in range(bid, upper, nb):
        # Pass A: one sweep for the flat-H*D sum-of-squares AND the mix dots
        # (dots on the RAW streams; rstd is applied afterwards — the flat fp32
        # normalized tensor never exists).
        ssq = ct.zeros((TILE_M, 1), dtype=ct.float32)
        acc = ct.zeros((TILE_M, NMIXP), dtype=ct.float32)
        for kc in range(NCH):
            xf = ct.astype(
                ct.load(X, index=(i, kc), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
                ct.float32,
            )
            ssq = ssq + ct.sum(xf * xf, axis=1, keepdims=True)
            # fn tile, loaded transposed, decomposed into three bf16 terms
            # (24 mantissa bits total = fp32-accurate through the MMA).
            ftf = ct.astype(
                ct.load(FN, index=(kc, 0), shape=(TILE_K, NMIXP), order=(1, 0), padding_mode=PAD_ZERO, latency=4),
                ct.float32,
            )
            fh = ct.astype(ftf, ct.bfloat16)
            f1 = ftf - ct.astype(fh, ct.float32)
            fm = ct.astype(f1, ct.bfloat16)
            fl = ct.astype(f1 - ct.astype(fm, ct.float32), ct.bfloat16)
            part = ct.zeros((TILE_M, NMIXP), dtype=ct.float32)
            if SPLITX == 1:
                xh = ct.astype(xf, ct.bfloat16)
                x1 = xf - ct.astype(xh, ct.float32)
                xm = ct.astype(x1, ct.bfloat16)
                xl = ct.astype(x1 - ct.astype(xm, ct.float32), ct.bfloat16)
                part = ct.mma(xh, fh, part)
                part = ct.mma(xh, fm, part)
                part = ct.mma(xh, fl, part)
                part = ct.mma(xm, fh, part)
                part = ct.mma(xm, fm, part)
                part = ct.mma(xl, fh, part)
            else:
                xh = ct.astype(xf, ct.bfloat16)
                part = ct.mma(xh, fh, part)
                part = ct.mma(xh, fm, part)
                part = ct.mma(xh, fl, part)
            acc = acc + part

        r = ct.rsqrt(ssq * INV_HD + RMS_EPS)
        ct.store(RSTD, index=(i,), tile=ct.reshape(r, (TILE_M,)), allow_tma=False)
        accr = acc * r
        ct.store(MIX, index=(i, 0), tile=accr, allow_tma=False)

        post_w = ct.extract(accr, (0, 1), (TILE_M, H))
        if H == 4:
            comb_w = ct.cat((ct.extract(accr, (0, 1), (TILE_M, 8)), ct.extract(accr, (0, 2), (TILE_M, 8))), axis=1)
        else:  # H == 2
            comb_w = ct.extract(accr, (0, 1), (TILE_M, 4))

        post = ct.mul(2.0, _sigmoid(post_w * s1 + b_post))
        ct.store(POST, index=(i, 0), tile=post, allow_tma=False)

        # Softmax + Sinkhorn, entirely in registers on (TILE_M, H, H).
        logits = ct.reshape(comb_w, (TILE_M, H, H)) * s2 + b_comb
        mx = ct.max(logits, axis=2, keepdims=True)
        e = ct.exp(logits - mx)
        sm = e / ct.sum(e, axis=2, keepdims=True)
        comb = sm + HC_EPS
        comb = comb / (ct.sum(comb, axis=1, keepdims=True) + HC_EPS)
        for _it in range(ITERS - 1):
            comb = comb / (ct.sum(comb, axis=2, keepdims=True) + HC_EPS)
            comb = comb / (ct.sum(comb, axis=1, keepdims=True) + HC_EPS)
        ct.store(COMB, index=(i, 0), tile=ct.reshape(comb, (TILE_M, HH)), allow_tma=False)


# ---------------------------------------------------------------------------
# Kernel HC1 forward, stage 2 (collapse): pre-weighted stream collapse,
# recomputing `pre` from the saved mix logits. Kept out of _hc_fwd on purpose
# (see the module docstring's compile-time strategy note 2).
# ---------------------------------------------------------------------------
@ct.kernel(occupancy=1)
def _hc_collapse_fwd(
    X,  # (M, H*D) input streams
    MIX,  # (M, NMIXP) fp32 saved mix logits (rstd already applied)
    BASE,
    SCALE,
    COL,  # (M, D) out, X dtype
    NCD,  # runtime: D // TILE_K
    TILE_M: ConstInt,
    TILE_K: ConstInt,
    H: ConstInt,
    NMIXP: ConstInt,
    HC_EPS: ConstFloat,
):
    bid = ct.bid(0)
    nb = ct.num_blocks(0)
    M = X.shape[0]
    upper = (M + TILE_M - 1) // TILE_M

    bt = ct.astype(ct.load(BASE, index=(0,), shape=(NMIXP,), padding_mode=PAD_ZERO), ct.float32)
    b_pre = ct.reshape(ct.extract(bt, (0,), (H,)), (1, H))
    st = ct.astype(ct.load(SCALE, index=(0,), shape=(4,), padding_mode=PAD_ZERO), ct.float32)
    s0 = ct.reshape(ct.extract(st, (0,), (1,)), (1, 1))

    for i in range(bid, upper, nb):
        mixt = ct.load(MIX, index=(i, 0), shape=(TILE_M, NMIXP), padding_mode=PAD_ZERO)
        pre_w = ct.extract(mixt, (0, 0), (TILE_M, H))
        pre = _sigmoid(pre_w * s0 + b_pre) + HC_EPS
        for kd in range(NCD):
            colacc = ct.zeros((TILE_M, TILE_K), dtype=ct.float32)
            for hh in range(H):
                xh2 = ct.astype(
                    ct.load(X, index=(i, hh * NCD + kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
                    ct.float32,
                )
                colacc = colacc + ct.extract(pre, (0, hh), (TILE_M, 1)) * xh2
            ct.store(COL, index=(i, kd), tile=ct.astype(colacc, COL.dtype), allow_tma=False, latency=3)


# ---------------------------------------------------------------------------
# Kernel HC1 backward, stage 1a (token-parallel, tiny bandwidth): the
# post/comb sigmoid + Sinkhorn reverse pass. Never touches X or DCOL, so it
# reads/writes only a few hundred bytes per token. Kept separate from the
# X-streaming stage 1b for the same tileiras compile-pathology reason as the
# forward split (module docstring, note 2) — each half compiles in ~1-3 s
# where the fused version took 7+ s per specialization.
#
# Stores A rows [H:] (pre columns zeroed; stage 1b fills them), the raw
# post+comb csum partial in MISC col 1, and the post/comb halves of the
# per-CTA d_base / d_scale partials.
# ---------------------------------------------------------------------------
@ct.kernel(occupancy=1)
def _hc_bwd_sink(
    MIX,  # (M, NMIXP) saved
    RSTD,  # (M,) saved
    DPOST,  # (M, H) fp32 incoming grad
    DCOMB,  # (M, H*H) fp32 incoming grad
    BASE,
    SCALE,
    A,  # (M, NMIXP) fp32 out: a_j = g_mix_j * rstd (fn-row order; pre cols 0)
    MISC,  # (M, 8) fp32 out: col 1 <- csum_postcomb (raw, no rstd)
    SKY,  # (M, (2*ITERS-1)*H*H) fp32 scratch: Sinkhorn step outputs
    SKT,  # (M, (2*ITERS-1)*H) fp32 scratch: Sinkhorn step divisors
    DBP,  # (G, NMIXP) fp32 per-CTA d_base partials (pre cols 0)
    DSP,  # (G, 4) fp32 per-CTA d_scale partials [0, ds1, ds2, 0]
    ITERS,  # runtime: Sinkhorn iterations
    TILE_M: ConstInt,
    H: ConstInt,
    NMIXP: ConstInt,
    HC_EPS: ConstFloat,
):
    bid = ct.bid(0)
    nb = ct.num_blocks(0)
    M = MIX.shape[0]
    upper = (M + TILE_M - 1) // TILE_M
    HH = H * H

    bt = ct.astype(ct.load(BASE, index=(0,), shape=(NMIXP,), padding_mode=PAD_ZERO), ct.float32)
    st = ct.astype(ct.load(SCALE, index=(0,), shape=(4,), padding_mode=PAD_ZERO), ct.float32)
    b_post = ct.reshape(ct.extract(bt, (1,), (H,)), (1, H))
    if H == 4:
        b_comb = ct.reshape(ct.cat((ct.extract(bt, (1,), (8,)), ct.extract(bt, (2,), (8,))), axis=0), (1, H, H))
    else:  # H == 2
        b_comb = ct.reshape(ct.extract(bt, (1,), (4,)), (1, H, H))
    s1 = ct.reshape(ct.extract(st, (1,), (1,)), (1, 1))
    s2 = ct.reshape(ct.extract(st, (2,), (1,)), (1, 1))

    db_post = ct.zeros((1, H), dtype=ct.float32)
    db_comb = ct.zeros((1, HH), dtype=ct.float32)
    ds1 = ct.zeros((1, 1), dtype=ct.float32)
    ds2 = ct.zeros((1, 1), dtype=ct.float32)

    for i in range(bid, upper, nb):
        r = ct.reshape(ct.load(RSTD, index=(i,), shape=(TILE_M,), padding_mode=PAD_ZERO), (TILE_M, 1))
        mixt = ct.load(MIX, index=(i, 0), shape=(TILE_M, NMIXP), padding_mode=PAD_ZERO)

        post_w = ct.extract(mixt, (0, 1), (TILE_M, H))
        if H == 4:
            comb_w = ct.cat((ct.extract(mixt, (0, 1), (TILE_M, 8)), ct.extract(mixt, (0, 2), (TILE_M, 8))), axis=1)
        else:  # H == 2
            comb_w = ct.extract(mixt, (0, 1), (TILE_M, 4))

        dpost = ct.astype(ct.load(DPOST, index=(i, 0), shape=(TILE_M, H), padding_mode=PAD_ZERO), ct.float32)
        spost = _sigmoid(post_w * s1 + b_post)
        gz_post = ct.mul(2.0, dpost * spost * ct.sub(1.0, spost))
        db_post = db_post + ct.sum(gz_post, axis=0, keepdims=True)
        ds1 = ds1 + ct.sum(ct.sum(gz_post * post_w, axis=1, keepdims=True), axis=0, keepdims=True)
        gw_post = gz_post * s1
        csum = ct.sum(gw_post * post_w, axis=1, keepdims=True)
        a_post = gw_post * r

        # Recompute the softmax + Sinkhorn chain forward, parking each
        # step's (output, divisor) in the tiny L2-resident scratch ...
        cw3 = ct.reshape(comb_w, (TILE_M, H, H))
        logits = cw3 * ct.reshape(s2, (1, 1, 1)) + b_comb
        mx = ct.max(logits, axis=2, keepdims=True)
        e = ct.exp(logits - mx)
        sm = e / ct.sum(e, axis=2, keepdims=True)
        y = sm + HC_EPS
        t = ct.sum(y, axis=1, keepdims=True) + HC_EPS
        y = y / t
        ct.store(SKY, index=(i, 0), tile=ct.reshape(y, (TILE_M, HH)), allow_tma=False)
        ct.store(SKT, index=(i, 0), tile=ct.reshape(t, (TILE_M, H)), allow_tma=False)
        for it in range(ITERS - 1):
            t = ct.sum(y, axis=2, keepdims=True) + HC_EPS
            y = y / t
            ct.store(SKY, index=(i, 1 + 2 * it), tile=ct.reshape(y, (TILE_M, HH)), allow_tma=False)
            ct.store(SKT, index=(i, 1 + 2 * it), tile=ct.reshape(t, (TILE_M, H)), allow_tma=False)
            t = ct.sum(y, axis=1, keepdims=True) + HC_EPS
            y = y / t
            ct.store(SKY, index=(i, 2 + 2 * it), tile=ct.reshape(y, (TILE_M, HH)), allow_tma=False)
            ct.store(SKT, index=(i, 2 + 2 * it), tile=ct.reshape(t, (TILE_M, H)), allow_tma=False)

        # ... then reverse-mode through the iterations. For a step
        # y = a / t with t = sum(a, axis) + eps:
        #   g_a = (g_y - sum(g_y * y, axis)) / t.
        # Divisors are clamped to 1e-30 only to keep zero-padded edge rows
        # (whose grads are zero) from producing 0/0 NaNs; real divisors
        # are >= hc_eps.
        g = ct.reshape(
            ct.astype(ct.load(DCOMB, index=(i, 0), shape=(TILE_M, HH), padding_mode=PAD_ZERO), ct.float32),
            (TILE_M, H, H),
        )
        for it2 in range(ITERS - 1):
            it = ITERS - 2 - it2
            yk = ct.reshape(
                ct.load(SKY, index=(i, 2 + 2 * it), shape=(TILE_M, HH), padding_mode=PAD_ZERO), (TILE_M, H, H)
            )
            tk = ct.maximum(
                ct.reshape(
                    ct.load(SKT, index=(i, 2 + 2 * it), shape=(TILE_M, H), padding_mode=PAD_ZERO), (TILE_M, 1, H)
                ),
                1e-30,
            )
            g = (g - ct.sum(g * yk, axis=1, keepdims=True)) / tk
            yk = ct.reshape(
                ct.load(SKY, index=(i, 1 + 2 * it), shape=(TILE_M, HH), padding_mode=PAD_ZERO), (TILE_M, H, H)
            )
            tk = ct.maximum(
                ct.reshape(
                    ct.load(SKT, index=(i, 1 + 2 * it), shape=(TILE_M, H), padding_mode=PAD_ZERO), (TILE_M, H, 1)
                ),
                1e-30,
            )
            g = (g - ct.sum(g * yk, axis=2, keepdims=True)) / tk
        yk = ct.reshape(ct.load(SKY, index=(i, 0), shape=(TILE_M, HH), padding_mode=PAD_ZERO), (TILE_M, H, H))
        tk = ct.maximum(
            ct.reshape(ct.load(SKT, index=(i, 0), shape=(TILE_M, H), padding_mode=PAD_ZERO), (TILE_M, 1, H)),
            1e-30,
        )
        g = (g - ct.sum(g * yk, axis=1, keepdims=True)) / tk
        g = sm * (g - ct.sum(g * sm, axis=2, keepdims=True))  # softmax VJP

        db_comb = db_comb + ct.reshape(ct.sum(g, axis=0, keepdims=True), (1, HH))
        ds2 = ds2 + ct.reshape(
            ct.sum(ct.sum(ct.sum(g * cw3, axis=2, keepdims=True), axis=1, keepdims=True), axis=0, keepdims=True),
            (1, 1),
        )
        gw_comb = ct.reshape(g, (TILE_M, HH)) * s2
        csum = csum + ct.sum(gw_comb * comb_w, axis=1, keepdims=True)
        a_comb = gw_comb * r

        # Assemble the fn-row-ordered coefficient row (pre columns zero;
        # stage 1b overwrites them) and store once.
        zH = ct.zeros((TILE_M, H), dtype=ct.float32)
        if H == 4:
            z8 = ct.zeros((TILE_M, 8), dtype=ct.float32)
            afull = ct.cat(
                (
                    ct.cat((ct.cat((zH, a_post), axis=1), ct.extract(a_comb, (0, 0), (TILE_M, 8))), axis=1),
                    ct.cat((ct.extract(a_comb, (0, 1), (TILE_M, 8)), z8), axis=1),
                ),
                axis=1,
            )
        else:  # H == 2
            afull = ct.cat((ct.cat((zH, a_post), axis=1), a_comb), axis=1)
        ct.store(A, index=(i, 0), tile=afull, allow_tma=False)

        # Raw post+comb csum partial; stage 1b adds the pre part and applies
        # rstd^2 / (H*D) for the final RMSNorm x-path coefficient.
        ct.store(MISC, index=(i, 1), tile=csum, allow_tma=False)

    # Per-CTA partials, fn-row order (host reduces in fixed order).
    zHr = ct.zeros((1, H), dtype=ct.float32)
    if H == 4:
        z8r = ct.zeros((1, 8), dtype=ct.float32)
        dbfull = ct.cat(
            (
                ct.cat((ct.cat((zHr, db_post), axis=1), ct.extract(db_comb, (0, 0), (1, 8))), axis=1),
                ct.cat((ct.extract(db_comb, (0, 1), (1, 8)), z8r), axis=1),
            ),
            axis=1,
        )
    else:  # H == 2
        dbfull = ct.cat((ct.cat((zHr, db_post), axis=1), db_comb), axis=1)
    ct.store(DBP, index=(bid, 0), tile=dbfull, allow_tma=False)
    z1 = ct.zeros((1, 1), dtype=ct.float32)
    ct.store(
        DSP,
        index=(bid, 0),
        tile=ct.cat((ct.cat((z1, ds1), axis=1), ct.cat((ds2, z1), axis=1)), axis=1),
        allow_tma=False,
    )


# ---------------------------------------------------------------------------
# Kernel HC1 backward, stage 1b (token-parallel, streams X and DCOL): the
# d_pre reduction. Fills A's pre columns, the pre slots of MISC (final c and
# the saved pre weights for stage 2), and the pre halves of d_base / d_scale.
# Launched after stage 1a (same stream) so MISC col 1 is ready.
# ---------------------------------------------------------------------------
@ct.kernel(occupancy=1)
def _hc_bwd_pre(
    X,  # (M, H*D)
    DCOL,  # (M, D) incoming grad
    MIX,  # (M, NMIXP) saved
    RSTD,  # (M,) saved
    BASE,
    SCALE,
    A,  # (M, NMIXP): pre columns [0:H] written here
    MISC,  # (M, 8): col 0 <- c (reads col 1 from stage 1a), cols 4:4+H <- pre
    DBP,  # (G, H) fp32 per-CTA d_base pre-row partials
    DSP,  # (G, 4) fp32 per-CTA d_scale partials [ds0, 0, 0, 0]
    NCD,  # runtime: D // TILE_K
    INV_HD,  # runtime: 1.0 / (H*D)
    TILE_M: ConstInt,
    TILE_K: ConstInt,
    H: ConstInt,
    NMIXP: ConstInt,
    HC_EPS: ConstFloat,
):
    bid = ct.bid(0)
    nb = ct.num_blocks(0)
    M = X.shape[0]
    upper = (M + TILE_M - 1) // TILE_M

    bt = ct.astype(ct.load(BASE, index=(0,), shape=(NMIXP,), padding_mode=PAD_ZERO), ct.float32)
    b_pre = ct.reshape(ct.extract(bt, (0,), (H,)), (1, H))
    st = ct.astype(ct.load(SCALE, index=(0,), shape=(4,), padding_mode=PAD_ZERO), ct.float32)
    s0 = ct.reshape(ct.extract(st, (0,), (1,)), (1, 1))

    db_pre = ct.zeros((1, H), dtype=ct.float32)
    ds0 = ct.zeros((1, 1), dtype=ct.float32)

    for i in range(bid, upper, nb):
        # d_pre_h = sum_d dcol[m, d] * x[m, h, d]. Elementwise partial-product
        # accumulators per stream; ONE reduction per stream at the end (per-
        # chunk reductions measure ~10x slower on this toolchain).
        pp0 = ct.zeros((TILE_M, TILE_K), dtype=ct.float32)
        pp1 = ct.zeros((TILE_M, TILE_K), dtype=ct.float32)
        if H == 4:
            pp2 = ct.zeros((TILE_M, TILE_K), dtype=ct.float32)
            pp3 = ct.zeros((TILE_M, TILE_K), dtype=ct.float32)
        for kd in range(NCD):
            dcol = ct.astype(
                ct.load(DCOL, index=(i, kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
                ct.float32,
            )
            x0 = ct.astype(
                ct.load(X, index=(i, kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10), ct.float32
            )
            pp0 = pp0 + dcol * x0
            x1 = ct.astype(
                ct.load(X, index=(i, NCD + kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10), ct.float32
            )
            pp1 = pp1 + dcol * x1
            if H == 4:
                x2 = ct.astype(
                    ct.load(X, index=(i, 2 * NCD + kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
                    ct.float32,
                )
                pp2 = pp2 + dcol * x2
                x3 = ct.astype(
                    ct.load(X, index=(i, 3 * NCD + kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
                    ct.float32,
                )
                pp3 = pp3 + dcol * x3
        if H == 4:
            gpre = ct.cat(
                (
                    ct.cat((ct.sum(pp0, axis=1, keepdims=True), ct.sum(pp1, axis=1, keepdims=True)), axis=1),
                    ct.cat((ct.sum(pp2, axis=1, keepdims=True), ct.sum(pp3, axis=1, keepdims=True)), axis=1),
                ),
                axis=1,
            )
        else:
            gpre = ct.cat((ct.sum(pp0, axis=1, keepdims=True), ct.sum(pp1, axis=1, keepdims=True)), axis=1)

        r = ct.reshape(ct.load(RSTD, index=(i,), shape=(TILE_M,), padding_mode=PAD_ZERO), (TILE_M, 1))
        mixt = ct.load(MIX, index=(i, 0), shape=(TILE_M, NMIXP), padding_mode=PAD_ZERO)
        pre_w = ct.extract(mixt, (0, 0), (TILE_M, H))

        spre = _sigmoid(pre_w * s0 + b_pre)
        gz_pre = gpre * spre * ct.sub(1.0, spre)
        db_pre = db_pre + ct.sum(gz_pre, axis=0, keepdims=True)
        ds0 = ds0 + ct.sum(ct.sum(gz_pre * pre_w, axis=1, keepdims=True), axis=0, keepdims=True)
        gw_pre = gz_pre * s0
        csum = ct.sum(gw_pre * pre_w, axis=1, keepdims=True)
        ct.store(A, index=(i, 0), tile=gw_pre * r, allow_tma=False)  # pre columns [0:H]
        ct.store(MISC, index=(i, 4 // H), tile=spre + HC_EPS, allow_tma=False)  # (TILE_M, H) -> col 4

        # c = (rstd^2 / (H*D)) * sum_j g_mix_j * mix_j   (RMSNorm x-path
        # coeff); the post+comb csum partial comes from stage 1a via MISC.
        csum_pc = ct.load(MISC, index=(i, 1), shape=(TILE_M, 1), padding_mode=PAD_ZERO)
        c = (csum + csum_pc) * r * r * INV_HD
        ct.store(MISC, index=(i, 0), tile=c, allow_tma=False)

    ct.store(DBP, index=(bid, 0), tile=db_pre, allow_tma=False)
    z1 = ct.zeros((1, 1), dtype=ct.float32)
    ct.store(
        DSP,
        index=(bid, 0),
        tile=ct.cat((ct.cat((ds0, z1), axis=1), ct.cat((z1, z1), axis=1)), axis=1),
        allow_tma=False,
    )


# ---------------------------------------------------------------------------
# Kernel HC1 backward, stage 2 (column-parallel): d_streams and deterministic
# d_fn partials (one fixed-order partial per CTA, host does the final reduce).
# ---------------------------------------------------------------------------
@ct.kernel(occupancy=1)
def _hc_bwd_cols(
    X,  # (M, H*D)
    FN,  # ((2+H)*H, H*D)
    DCOL,  # (M, D) incoming collapse grad
    A,  # (M, NMIXP) from stage 1
    MISC,  # (M, 8) from stage 1
    DX,  # (M, H*D) out, X dtype
    DFNP,  # (SPLITS, NMIXP, H*D) fp32 partials
    NCD,  # runtime: D // TILE_K
    TILE_M: ConstInt,
    TILE_K: ConstInt,
    H: ConstInt,
    NMIX: ConstInt,
    NMIXP: ConstInt,
    SPLITX: ConstInt,
):
    kc = ct.bid(0)  # column chunk of the flat (H*D) axis
    sp = ct.bid(1)  # token split
    ns = ct.num_blocks(1)
    M = X.shape[0]
    upper = (M + TILE_M - 1) // TILE_M
    h = kc // NCD  # which stream this column chunk belongs to
    kcd = kc - h * NCD

    idx4 = ct.reshape(ct.arange(4, dtype=ct.int32), (1, 4))
    zero4 = ct.zeros((TILE_M, 4), dtype=ct.float32)
    # fn columns for this chunk, loaded once per CTA (rows beyond NMIX pad 0).
    fnc = ct.astype(ct.load(FN, index=(0, kc), shape=(NMIXP, TILE_K), padding_mode=PAD_ZERO, latency=4), ct.float32)
    dfn = ct.zeros((NMIXP, TILE_K), dtype=ct.float32)

    for i in range(sp, upper, ns):
        xf = ct.astype(
            ct.load(X, index=(i, kc), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
            ct.float32,
        )
        at = ct.load(A, index=(i, 0), shape=(TILE_M, NMIXP), padding_mode=PAD_ZERO)
        misc = ct.load(MISC, index=(i, 0), shape=(TILE_M, 8), padding_mode=PAD_ZERO)
        c = ct.extract(misc, (0, 0), (TILE_M, 1))
        pre4 = ct.extract(misc, (0, 1), (TILE_M, 4))
        preh = ct.sum(ct.where(ct.equal(idx4, h), pre4, zero4), axis=1, keepdims=True)
        dcol = ct.astype(
            ct.load(DCOL, index=(i, kcd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
            ct.float32,
        )
        # collapse path + RMSNorm x-path + linear path. The linear path is
        # K=NMIX only, so exact-fp32 broadcast FMAs beat an MMA here.
        dx = preh * dcol - c * xf
        for j in range(NMIX):
            dx = dx + ct.extract(at, (0, j), (TILE_M, 1)) * ct.extract(fnc, (j, 0), (1, TILE_K))
        ct.store(DX, index=(i, kc), tile=ct.astype(dx, DX.dtype), allow_tma=False, latency=3)

        # d_fn partial: a^T @ x via bf16 tensor-core MMAs on the multi-term
        # decomposition of `a` (and of x when x is not bf16).
        atT = ct.transpose(at)  # (NMIXP, TILE_M), tiny
        ah = ct.astype(atT, ct.bfloat16)
        a1 = atT - ct.astype(ah, ct.float32)
        am = ct.astype(a1, ct.bfloat16)
        al = ct.astype(a1 - ct.astype(am, ct.float32), ct.bfloat16)
        part = ct.zeros((NMIXP, TILE_K), dtype=ct.float32)
        if SPLITX == 1:
            xh = ct.astype(xf, ct.bfloat16)
            x1 = xf - ct.astype(xh, ct.float32)
            xm = ct.astype(x1, ct.bfloat16)
            xl = ct.astype(x1 - ct.astype(xm, ct.float32), ct.bfloat16)
            part = ct.mma(ah, xh, part)
            part = ct.mma(ah, xm, part)
            part = ct.mma(ah, xl, part)
            part = ct.mma(am, xh, part)
            part = ct.mma(am, xm, part)
            part = ct.mma(al, xh, part)
        else:
            xh = ct.astype(xf, ct.bfloat16)
            part = ct.mma(ah, xh, part)
            part = ct.mma(am, xh, part)
            part = ct.mma(al, xh, part)
        dfn = dfn + part

    ct.store(DFNP, index=(sp, 0, kc), tile=ct.reshape(dfn, (1, NMIXP, TILE_K)), allow_tma=False)


# ---------------------------------------------------------------------------
# Kernel HC2: decoder residual combine
# out[m, k, :] = post[m, k] * sub[m, :] + sum_j comb[m, j, k] * streams[m, j, :]
# ---------------------------------------------------------------------------
@ct.kernel(occupancy=1)
def _hc_combine_fwd(
    POST,  # (M, H) fp32
    COMB,  # (M, H*H) fp32
    SUB,  # (M, D) sublayer output
    HS,  # (M, H*D) streams
    OUT,  # (M, H*D)
    NCD,  # runtime: D // TILE_K
    TILE_M: ConstInt,
    TILE_K: ConstInt,
    H: ConstInt,
):
    bid = ct.bid(0)
    nb = ct.num_blocks(0)
    M = SUB.shape[0]
    upper = (M + TILE_M - 1) // TILE_M

    for i in range(bid, upper, nb):
        # Round post/comb through the stream dtype first (upstream .to(dtype)).
        post = ct.astype(
            ct.astype(ct.load(POST, index=(i, 0), shape=(TILE_M, H), padding_mode=PAD_ZERO), OUT.dtype),
            ct.float32,
        )
        comb = ct.astype(
            ct.astype(ct.load(COMB, index=(i, 0), shape=(TILE_M, H * H), padding_mode=PAD_ZERO), OUT.dtype),
            ct.float32,
        )
        for kd in range(NCD):
            sub = ct.astype(
                ct.load(SUB, index=(i, kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
                ct.float32,
            )
            h0 = ct.astype(
                ct.load(HS, index=(i, kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10), ct.float32
            )
            h1 = ct.astype(
                ct.load(HS, index=(i, NCD + kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10), ct.float32
            )
            if H == 4:
                h2 = ct.astype(
                    ct.load(HS, index=(i, 2 * NCD + kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
                    ct.float32,
                )
                h3 = ct.astype(
                    ct.load(HS, index=(i, 3 * NCD + kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
                    ct.float32,
                )
            for k in range(H):
                acc = ct.extract(post, (0, k), (TILE_M, 1)) * sub
                acc = acc + ct.extract(comb, (0, k), (TILE_M, 1)) * h0
                acc = acc + ct.extract(comb, (0, H + k), (TILE_M, 1)) * h1
                if H == 4:
                    acc = acc + ct.extract(comb, (0, 2 * H + k), (TILE_M, 1)) * h2
                    acc = acc + ct.extract(comb, (0, 3 * H + k), (TILE_M, 1)) * h3
                ct.store(OUT, index=(i, k * NCD + kd), tile=ct.astype(acc, OUT.dtype), allow_tma=False, latency=3)


@ct.kernel(occupancy=1)
def _hc_combine_bwd(
    GOUT,  # (M, H*D) incoming grad
    POST,
    COMB,
    SUB,
    HS,
    DSUB,  # (M, D) out (SUB dtype)
    DHS,  # (M, H*D) out (HS dtype)
    DPOST,  # (M, H) fp32 out
    DCOMB,  # (M, H*H) fp32 out
    NCD,  # runtime: D // TILE_K
    TILE_M: ConstInt,
    TILE_K: ConstInt,
    H: ConstInt,
    SPLITX: ConstInt,
):
    bid = ct.bid(0)
    nb = ct.num_blocks(0)
    M = SUB.shape[0]
    upper = (M + TILE_M - 1) // TILE_M
    HH = H * H

    for i in range(bid, upper, nb):
        post = ct.astype(
            ct.astype(ct.load(POST, index=(i, 0), shape=(TILE_M, H), padding_mode=PAD_ZERO), DHS.dtype),
            ct.float32,
        )
        comb = ct.astype(
            ct.astype(ct.load(COMB, index=(i, 0), shape=(TILE_M, HH), padding_mode=PAD_ZERO), DHS.dtype),
            ct.float32,
        )
        # dpost partial products (one reduction per stream at the end).
        q0 = ct.zeros((TILE_M, TILE_K), dtype=ct.float32)
        q1 = ct.zeros((TILE_M, TILE_K), dtype=ct.float32)
        if H == 4:
            q2 = ct.zeros((TILE_M, TILE_K), dtype=ct.float32)
            q3 = ct.zeros((TILE_M, TILE_K), dtype=ct.float32)
        dc = ct.zeros((TILE_M, H, H), dtype=ct.float32)
        for kd in range(NCD):
            sub = ct.astype(
                ct.load(SUB, index=(i, kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10), ct.float32
            )
            g0 = ct.astype(
                ct.load(GOUT, index=(i, kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10), ct.float32
            )
            g1 = ct.astype(
                ct.load(GOUT, index=(i, NCD + kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
                ct.float32,
            )
            if H == 4:
                g2 = ct.astype(
                    ct.load(GOUT, index=(i, 2 * NCD + kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
                    ct.float32,
                )
                g3 = ct.astype(
                    ct.load(GOUT, index=(i, 3 * NCD + kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
                    ct.float32,
                )
            h0 = ct.astype(
                ct.load(HS, index=(i, kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10), ct.float32
            )
            h1 = ct.astype(
                ct.load(HS, index=(i, NCD + kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10), ct.float32
            )
            if H == 4:
                h2 = ct.astype(
                    ct.load(HS, index=(i, 2 * NCD + kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
                    ct.float32,
                )
                h3 = ct.astype(
                    ct.load(HS, index=(i, 3 * NCD + kd), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10),
                    ct.float32,
                )

            # d_sub = sum_k post_k * g_k ; dpost partials.
            if H == 4:
                dsub = (
                    ct.extract(post, (0, 0), (TILE_M, 1)) * g0
                    + ct.extract(post, (0, 1), (TILE_M, 1)) * g1
                    + ct.extract(post, (0, 2), (TILE_M, 1)) * g2
                    + ct.extract(post, (0, 3), (TILE_M, 1)) * g3
                )
                q0 = q0 + g0 * sub
                q1 = q1 + g1 * sub
                q2 = q2 + g2 * sub
                q3 = q3 + g3 * sub
            else:
                dsub = ct.extract(post, (0, 0), (TILE_M, 1)) * g0 + ct.extract(post, (0, 1), (TILE_M, 1)) * g1
                q0 = q0 + g0 * sub
                q1 = q1 + g1 * sub
            ct.store(DSUB, index=(i, kd), tile=ct.astype(dsub, DSUB.dtype), allow_tma=False, latency=3)

            # d_stream_j = sum_k comb[j, k] * g_k.
            for j in range(H):
                if H == 4:
                    dh = (
                        ct.extract(comb, (0, j * H), (TILE_M, 1)) * g0
                        + ct.extract(comb, (0, j * H + 1), (TILE_M, 1)) * g1
                        + ct.extract(comb, (0, j * H + 2), (TILE_M, 1)) * g2
                        + ct.extract(comb, (0, j * H + 3), (TILE_M, 1)) * g3
                    )
                else:
                    dh = (
                        ct.extract(comb, (0, j * H), (TILE_M, 1)) * g0
                        + ct.extract(comb, (0, j * H + 1), (TILE_M, 1)) * g1
                    )
                ct.store(DHS, index=(i, j * NCD + kd), tile=ct.astype(dh, DHS.dtype), allow_tma=False, latency=3)

            # d_comb[j, k] = sum_d h_j * g_k : batched (TILE_M, H, TILE_K) @
            # (TILE_M, TILE_K, H) tensor-core MMA. bf16 inputs pass through
            # exactly; fp32 inputs use a 2-term bf16 decomposition.
            if H == 4:
                h3d = ct.cat(
                    (
                        ct.cat((ct.reshape(h0, (TILE_M, 1, TILE_K)), ct.reshape(h1, (TILE_M, 1, TILE_K))), axis=1),
                        ct.cat((ct.reshape(h2, (TILE_M, 1, TILE_K)), ct.reshape(h3, (TILE_M, 1, TILE_K))), axis=1),
                    ),
                    axis=1,
                )
                g3d = ct.cat(
                    (
                        ct.cat((ct.reshape(g0, (TILE_M, TILE_K, 1)), ct.reshape(g1, (TILE_M, TILE_K, 1))), axis=2),
                        ct.cat((ct.reshape(g2, (TILE_M, TILE_K, 1)), ct.reshape(g3, (TILE_M, TILE_K, 1))), axis=2),
                    ),
                    axis=2,
                )
            else:
                h3d = ct.cat((ct.reshape(h0, (TILE_M, 1, TILE_K)), ct.reshape(h1, (TILE_M, 1, TILE_K))), axis=1)
                g3d = ct.cat((ct.reshape(g0, (TILE_M, TILE_K, 1)), ct.reshape(g1, (TILE_M, TILE_K, 1))), axis=2)
            part = ct.zeros((TILE_M, H, H), dtype=ct.float32)
            hb = ct.astype(h3d, ct.bfloat16)
            gb = ct.astype(g3d, ct.bfloat16)
            if SPLITX == 1:
                hl = ct.astype(h3d - ct.astype(hb, ct.float32), ct.bfloat16)
                gl = ct.astype(g3d - ct.astype(gb, ct.float32), ct.bfloat16)
                part = ct.mma(hb, gb, part)
                part = ct.mma(hb, gl, part)
                part = ct.mma(hl, gb, part)
            else:
                part = ct.mma(hb, gb, part)
            dc = dc + part

        if H == 4:
            dpost = ct.cat(
                (
                    ct.cat((ct.sum(q0, axis=1, keepdims=True), ct.sum(q1, axis=1, keepdims=True)), axis=1),
                    ct.cat((ct.sum(q2, axis=1, keepdims=True), ct.sum(q3, axis=1, keepdims=True)), axis=1),
                ),
                axis=1,
            )
        else:
            dpost = ct.cat((ct.sum(q0, axis=1, keepdims=True), ct.sum(q1, axis=1, keepdims=True)), axis=1)
        ct.store(DPOST, index=(i, 0), tile=dpost, allow_tma=False)
        ct.store(DCOMB, index=(i, 0), tile=ct.reshape(dc, (TILE_M, HH)), allow_tma=False)


# ---------------------------------------------------------------------------
# Host-side configuration and autograd wrappers
# ---------------------------------------------------------------------------


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _hc_supported(H: int, D: int) -> bool:
    """Kernel contract: 2 or 4 streams (MISC packs `pre` into a 4-wide slot)
    and a power-of-two hidden size that a >=128-wide tile divides."""
    return H in (2, 4) and _is_pow2(D) and D >= 128


def _nmixp(H: int) -> int:
    """Padded mix width. Head calls use the same full (2+H)*H row layout as a
    regular site (their fn/base rows zero-pad inside the tile loads), so this
    depends on H only and head/site calls share every kernel binary."""
    nmix = (2 + H) * H
    return 8 if nmix <= 8 else 32


def _splitx(dtype) -> int:
    """bf16 activations pass through the MMA decomposition exactly; anything
    else (fp32/fp16) gets its own multi-term bf16 decomposition."""
    return 0 if dtype == torch.bfloat16 else 1


def _cdiv(a, b):
    return (a + b - 1) // b


def _hc1_fwd_cfg(M, D):
    tile_m = 16
    tile_k = min(256, D)
    g = min(get_sm_count(), _cdiv(M, tile_m))
    return tile_m, tile_k, g


def _hc1_bwd_cfg(M, D):
    tile_m = 4
    # 512-wide tiles for the real model geometry (D=4096); a single 256-wide
    # binary covers every smaller D so the unit-test matrix JITs one variant.
    tile_k = 512 if D >= 2048 else min(256, D)
    g = min(get_sm_count(), _cdiv(M, tile_m))
    return tile_m, tile_k, g


def _bwd_cols_cfg(M, H, D):
    tile_m = 16  # K dim of the d_fn partial MMA
    tile_k = min(256, D)
    nch = H * D // tile_k
    splits = max(1, min(max(1, (2 * get_sm_count()) // nch), _cdiv(M, tile_m)))
    return tile_m, tile_k, nch, splits


def _combine_cfg(M, D):
    tile_m = 4
    tile_k = min(256, D)
    g = min(get_sm_count(), _cdiv(M, tile_m))
    return tile_m, tile_k, g


class _FusedHyperConnectionFn(torch.autograd.Function):
    """Fused mHC mapping: (streams, fn, base, scale) -> (post, comb, collapsed)."""

    @staticmethod
    def forward(ctx, x, fn, base, scale, hc_mult, iters, rms_eps, hc_eps, head):
        B, S, H, D = x.shape
        assert hc_mult == H
        M = B * S
        x2 = x.contiguous().view(M, H * D)
        # Params go through the kernels in fp32 always. Upstream does the
        # same (`F.linear(flat, self.fn.float())`), so this is bit-parity —
        # and it sidesteps a hard tileiras codegen crash ("Return code 5,
        # failed to compile Tile IR program") on the bf16-fn H=2 (NMIXP=8)
        # specialization of _hc_bwd_cols, hit when a model is blanket-cast
        # to bf16 (the real model keeps these params fp32 via
        # _keep_in_fp32_modules_strict). No-ops for fp32 params.
        fn_c = fn.contiguous().float()
        base_f = base.float()
        scale_f = scale.float()
        nmixp = _nmixp(H)

        dev = x.device
        f32 = torch.float32
        # Allocated even for head calls (whose fn/base/scale rows zero-pad in
        # the kernel): the post/comb outputs are garbage there and discarded,
        # but sharing the site binaries avoids a second set of JIT variants.
        post = torch.empty(M, H, dtype=f32, device=dev)
        comb = torch.empty(M, H * H, dtype=f32, device=dev)
        col = torch.empty(M, D, dtype=x.dtype, device=dev)
        mix = torch.empty(M, nmixp, dtype=f32, device=dev)
        rstd = torch.empty(M, dtype=f32, device=dev)

        tile_m, tile_k, g = _hc1_fwd_cfg(M, D)
        stream = torch.cuda.current_stream()
        ct.launch(
            stream,
            (g,),
            _hc_fwd,
            (
                x2,
                fn_c,
                base_f,
                scale_f,
                post,
                comb,
                mix,
                rstd,
                H * D // tile_k,
                int(iters),
                1.0 / (H * D),
                tile_m,
                tile_k,
                H,
                nmixp,
                float(rms_eps),
                float(hc_eps),
                _splitx(x.dtype),
            ),
        )
        ct.launch(
            stream,
            (g,),
            _hc_collapse_fwd,
            (x2, mix, base_f, scale_f, col, D // tile_k, tile_m, tile_k, H, nmixp, float(hc_eps)),
        )

        ctx.save_for_backward(x2, fn_c, base_f, scale_f, mix, rstd)
        ctx.dims = (B, S, H, D, int(iters), float(hc_eps), bool(head))
        ctx.param_dtypes = (fn.dtype, base.dtype, scale.dtype)
        if head:
            return col.view(B, S, D)
        return post.view(B, S, H), comb.view(B, S, H, H), col.view(B, S, D)

    @staticmethod
    def backward(ctx, *grads):
        x2, fn, base, scale, mix, rstd = ctx.saved_tensors
        B, S, H, D, iters, hc_eps, head = ctx.dims
        M = B * S
        HH = H * H
        dev = x2.device
        f32 = torch.float32
        nmixp = _nmixp(H)
        nmix = (2 + H) * H  # full site layout; head grads are sliced below

        if head:
            (dcol,) = grads
            # Zero post/comb grads: every gradient the shared kernels emit is
            # then exactly the head's pre-group gradient.
            dpost = torch.zeros(M, H, dtype=f32, device=dev)
            dcomb = torch.zeros(M, HH, dtype=f32, device=dev)
        else:
            dpost, dcomb, dcol = grads
            dpost = dpost.contiguous().view(M, H).to(f32)
            dcomb = dcomb.contiguous().view(M, HH).to(f32)
        nsteps = 2 * iters - 1
        sky = torch.empty(M, nsteps * HH, dtype=f32, device=dev)
        skt = torch.empty(M, nsteps * H, dtype=f32, device=dev)
        dcol = dcol.contiguous().view(M, D)

        a = torch.empty(M, nmixp, dtype=f32, device=dev)
        misc = torch.empty(M, 8, dtype=f32, device=dev)

        tile_m, tile_k, g = _hc1_bwd_cfg(M, D)
        dbp_s = torch.empty(g, nmixp, dtype=f32, device=dev)
        dsp_s = torch.empty(g, 4, dtype=f32, device=dev)
        dbp_p = torch.empty(g, H, dtype=f32, device=dev)
        dsp_p = torch.empty(g, 4, dtype=f32, device=dev)

        stream = torch.cuda.current_stream()
        # Stage 1a (sinkhorn / post+comb, tiny bandwidth) then 1b (d_pre
        # sweep over X and DCOL); 1b consumes 1a's MISC col-1 partial.
        ct.launch(
            stream,
            (g,),
            _hc_bwd_sink,
            (
                mix,
                rstd,
                dpost,
                dcomb,
                base,
                scale,
                a,
                misc,
                sky,
                skt,
                dbp_s,
                dsp_s,
                int(iters),
                tile_m,
                H,
                nmixp,
                hc_eps,
            ),
        )
        ct.launch(
            stream,
            (g,),
            _hc_bwd_pre,
            (
                x2,
                dcol,
                mix,
                rstd,
                base,
                scale,
                a,
                misc,
                dbp_p,
                dsp_p,
                D // tile_k,
                1.0 / (H * D),
                tile_m,
                tile_k,
                H,
                nmixp,
                hc_eps,
            ),
        )

        tile_m2, tile_k2, nch, splits = _bwd_cols_cfg(M, H, D)
        dx = torch.empty_like(x2)
        dfnp = torch.empty(splits, nmixp, H * D, dtype=f32, device=dev)
        ct.launch(
            stream,
            (nch, splits),
            _hc_bwd_cols,
            (x2, fn, dcol, a, misc, dx, dfnp, D // tile_k2, tile_m2, tile_k2, H, nmix, nmixp, _splitx(x2.dtype)),
        )

        # Deterministic fixed-order final reduces (no float atomics). Slicing
        # to the actual parameter sizes drops the zero-padded rows for head
        # calls (fn is (H, H*D), base (H,), scale (1,) there).
        dfn = dfnp.sum(0)[: fn.shape[0]]
        dbase_full = dbp_s.sum(0)
        dbase_full[:H] = dbase_full[:H] + dbp_p.sum(0)  # sink wrote zeros in the pre slots
        dbase = dbase_full[: base.shape[0]]
        dscale = (dsp_s.sum(0) + dsp_p.sum(0))[: scale.shape[0]]

        return (
            dx.view(B, S, H, D),
            dfn.to(ctx.param_dtypes[0]),
            dbase.to(ctx.param_dtypes[1]),
            dscale.to(ctx.param_dtypes[2]),
            None,
            None,
            None,
            None,
            None,
        )


class _FusedHCCombineFn(torch.autograd.Function):
    """Decoder residual combine: post*sub + comb^T applied over the stream axis."""

    @staticmethod
    def forward(ctx, post, comb, sub, hs):
        B, S, H, D = hs.shape
        M = B * S
        post_c = post.contiguous().view(M, H)
        comb_c = comb.contiguous().view(M, H * H)
        sub_c = sub.contiguous().view(M, D)
        hs_c = hs.contiguous().view(M, H * D)
        out = torch.empty_like(hs_c)

        tile_m, tile_k, g = _combine_cfg(M, D)
        stream = torch.cuda.current_stream()
        ct.launch(stream, (g,), _hc_combine_fwd, (post_c, comb_c, sub_c, hs_c, out, D // tile_k, tile_m, tile_k, H))

        ctx.save_for_backward(post_c, comb_c, sub_c, hs_c)
        ctx.dims = (B, S, H, D)
        return out.view(B, S, H, D)

    @staticmethod
    def backward(ctx, gout):
        post, comb, sub, hs = ctx.saved_tensors
        B, S, H, D = ctx.dims
        M = B * S
        gout_c = gout.contiguous().view(M, H * D)

        dsub = torch.empty_like(sub)
        dhs = torch.empty_like(hs)
        dpost = torch.empty(M, H, dtype=torch.float32, device=hs.device)
        dcomb = torch.empty(M, H * H, dtype=torch.float32, device=hs.device)

        tile_m, tile_k, g = _combine_cfg(M, D)
        stream = torch.cuda.current_stream()
        ct.launch(
            stream,
            (g,),
            _hc_combine_bwd,
            (gout_c, post, comb, sub, hs, dsub, dhs, dpost, dcomb, D // tile_k, tile_m, tile_k, H, _splitx(hs.dtype)),
        )
        return (
            dpost.view(B, S, H).to(post.dtype),
            dcomb.view(B, S, H, H).to(comb.dtype),
            dsub.view(B, S, D),
            dhs.view(B, S, H, D),
        )


def fused_hyper_connection(hidden_streams, fn, base, scale, hc_mult, sinkhorn_iters, rms_eps=1e-6, hc_eps=1e-6):
    """Fused DeepSeek-V4 mHC mapping.

    Args:
        hidden_streams: ``[B, S, hc_mult, D]`` residual streams (any float dtype).
        fn / base / scale: the ``DeepseekV4HyperConnection`` parameters.
        hc_mult, sinkhorn_iters, rms_eps, hc_eps: config scalars.

    Returns:
        ``(post [B,S,H] fp32, comb [B,S,H,H] fp32, collapsed [B,S,D] input dtype)``
        — exactly what ``DeepseekV4HyperConnection.forward`` returns.
    """
    return _FusedHyperConnectionFn.apply(
        hidden_streams, fn, base, scale, hc_mult, sinkhorn_iters, rms_eps, hc_eps, False
    )


def fused_hyper_head(hidden_streams, hc_fn, hc_base, hc_scale, hc_mult, rms_eps=1e-6, hc_eps=1e-6):
    """Fused DeepSeek-V4 HyperHead (final stream collapse): ``[B,S,H,D] -> [B,S,D]``."""
    return _FusedHyperConnectionFn.apply(hidden_streams, hc_fn, hc_base, hc_scale, hc_mult, 1, rms_eps, hc_eps, True)


def fused_hc_combine(post, comb, sublayer_out, hidden_streams):
    """Fused decoder-layer residual combine (one pass over ``[B, S, H, D]``):

    ``out[..., k, :] = post[..., k].to(dtype) * sublayer_out
                       + sum_j comb[..., j, k].to(dtype) * hidden_streams[..., j, :]``
    """
    return _FusedHCCombineFn.apply(post, comb, sublayer_out, hidden_streams)


# ---------------------------------------------------------------------------
# Drop-in transformers modules (built lazily so importing bastile.ops does not
# pull in transformers).
# ---------------------------------------------------------------------------

_patch_classes = None


def get_deepseek_v4_patch_classes():
    """(CuTileDeepseekV4HyperConnection, CuTileDeepseekV4HyperHead,
    CuTileDeepseekV4DecoderLayer) — subclasses of the upstream modules (so
    ``_init_weights`` isinstance dispatch and state dicts keep working) whose
    forwards run the fused CuTile kernels, falling back to the upstream path
    off-GPU or for unsupported geometry."""
    global _patch_classes
    if _patch_classes is not None:
        return _patch_classes

    from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
        DeepseekV4DecoderLayer,
        DeepseekV4HyperConnection,
        DeepseekV4HyperHead,
    )

    class CuTileDeepseekV4HyperConnection(DeepseekV4HyperConnection):
        """DeepseekV4HyperConnection backed by the fused CuTile mHC kernel."""

        def forward(self, hidden_streams):
            if hidden_streams.is_cuda and _hc_supported(self.hc_mult, hidden_streams.shape[-1]):
                return fused_hyper_connection(
                    hidden_streams,
                    self.fn,
                    self.base,
                    self.scale,
                    self.hc_mult,
                    self.hc_sinkhorn_iters,
                    self.input_norm.eps,
                    self.hc_eps,
                )
            return super().forward(hidden_streams)

    class CuTileDeepseekV4HyperHead(DeepseekV4HyperHead):
        """DeepseekV4HyperHead backed by the fused CuTile collapse kernel."""

        def forward(self, x):
            if x.is_cuda and _hc_supported(self.hc_mult, x.shape[-1]):
                return fused_hyper_head(
                    x,
                    self.hc_fn,
                    self.hc_base,
                    self.hc_scale,
                    self.hc_mult,
                    self.input_norm.eps,
                    self.eps,
                )
            return super().forward(x)

    class CuTileDeepseekV4DecoderLayer(DeepseekV4DecoderLayer):
        """DeepseekV4DecoderLayer with the mHC residual combine fused into one
        kernel per site (upstream: broadcast mul + HxH matmul + add chain)."""

        def forward(self, hidden_states, input_ids=None, **kwargs):
            fused = hidden_states.is_cuda and _hc_supported(self.attn_hc.hc_mult, hidden_states.shape[-1])
            dtype = hidden_states.dtype

            post, comb, collapsed = self.attn_hc(hidden_states)
            attn_output, _ = self.self_attn(self.input_layernorm(collapsed), **kwargs)
            if fused:
                hidden_states = fused_hc_combine(post, comb, attn_output, hidden_states)
            else:
                hidden_states = post.to(dtype).unsqueeze(-1) * attn_output.unsqueeze(-2) + torch.matmul(
                    comb.to(dtype).transpose(-1, -2), hidden_states
                )

            post, comb, collapsed = self.ffn_hc(hidden_states)
            mlp_output = self.mlp(self.post_attention_layernorm(collapsed), input_ids=input_ids)
            if fused:
                return fused_hc_combine(post, comb, mlp_output, hidden_states)
            return post.to(dtype).unsqueeze(-1) * mlp_output.unsqueeze(-2) + torch.matmul(
                comb.to(dtype).transpose(-1, -2), hidden_states
            )

    _patch_classes = (
        CuTileDeepseekV4HyperConnection,
        CuTileDeepseekV4HyperHead,
        CuTileDeepseekV4DecoderLayer,
    )
    return _patch_classes


def __getattr__(name):
    lazy = {
        "CuTileDeepseekV4HyperConnection": 0,
        "CuTileDeepseekV4HyperHead": 1,
        "CuTileDeepseekV4DecoderLayer": 2,
    }
    if name in lazy:
        return get_deepseek_v4_patch_classes()[lazy[name]]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
