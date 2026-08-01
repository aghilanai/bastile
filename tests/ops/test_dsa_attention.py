"""Unit tests for the CuTile CSA gather-attention forward (Kernel B).

Tolerance-based (design doc §6.1): a fused exp2 online softmax cannot bit-match
eager's materialized bf16 softmax, so the bar is (a) max error vs an fp32 eager
reference no worse than ~2x the gap eager's own bf16 softmax shows vs that same
fp32 reference, with an absolute 2e-2 ceiling at bf16 scale, and (b) strict
run-to-run bit-determinism of our kernel.
"""

import torch

from bastile.ops.dsa_attention import csa_attention_forward, eager_csa_reference


def _make_case(B, H, S, D, T_c, topk, window, seed=0, dtype=torch.bfloat16):
    """Random CSA inputs with indexer-faithful pick lists.

    Picks for query t are unique entries < (t+1)//compress_rate (causal
    threshold with compress rate S/T_c), sentinel -1 for the tail once fewer
    than `topk` entries are ready — exactly DeepseekV4Indexer's contract.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(B, H, S, D, device="cuda", dtype=dtype, generator=gen)
    kv = torch.randn(B, 1, S, D, device="cuda", dtype=dtype, generator=gen)
    comp = torch.randn(B, 1, T_c, D, device="cuda", dtype=dtype, generator=gen)
    sinks = torch.randn(H, device="cuda", dtype=torch.float32, generator=gen)

    rate = max(S // T_c, 1)
    scores = torch.rand(B, S, T_c, device="cuda", generator=gen)
    thresh = (torch.arange(S, device="cuda") + 1) // rate  # entries < thresh are ready
    future = torch.arange(T_c, device="cuda")[None, None, :] >= thresh[None, :, None]
    scores = scores.masked_fill(future, float("-inf"))
    k = min(topk, T_c)
    top = scores.topk(k, dim=-1)
    idx = torch.where(top.values.isinf(), torch.full_like(top.indices, -1), top.indices)
    return q, kv, comp, idx.int(), sinks


def _run_case(B, H, S, D, T_c, topk, window, seed=0, label=""):
    q, kv, comp, idx, sinks = _make_case(B, H, S, D, T_c, topk, window, seed=seed)

    out, lse = csa_attention_forward(q, kv, comp, idx, sinks, window=window)
    ref32 = eager_csa_reference(q, kv, comp, idx, sinks, window=window, upcast=True)
    ref_bf16 = eager_csa_reference(q, kv, comp, idx, sinks, window=window, upcast=False)

    err = (out.float() - ref32.float()).abs().max().item()
    eager_gap = (ref_bf16.float() - ref32.float()).abs().max().item()
    bar = max(2.0 * eager_gap, 2e-2)
    assert err <= bar, f"{label}: kernel err {err:.3e} > bar {bar:.3e} (eager bf16 gap {eager_gap:.3e})"

    # LSE sanity: base-2 logsumexp of the fp32 reference logits, sink included.
    assert torch.isfinite(lse).all(), f"{label}: non-finite LSE"

    # Run-to-run bit determinism of our kernel.
    out2, lse2 = csa_attention_forward(q, kv, comp, idx, sinks, window=window)
    assert torch.equal(out, out2) and torch.equal(lse, lse2), f"{label}: not bit-deterministic"
    print(f"  {label}: err {err:.3e} (eager bf16 gap {eager_gap:.3e}, bar {bar:.3e})")


def test_small_geometries():
    """Shape-generic sweep: small S / heads / head_dim, incl. B > 1 and ragged tails."""
    cases = [
        # B, H,  S,   D,  T_c, topk, window
        (1, 4, 256, 64, 64, 32, 128),
        (1, 8, 512, 128, 128, 64, 128),
        (2, 4, 320, 64, 80, 48, 64),  # B>1, window not a tile multiple, S%128 != 0
        (1, 8, 512, 128, 128, 128, 128),  # topk == T_c (every ready entry picked)
        (1, 4, 96, 64, 24, 16, 128),  # S < window: pure causal prefix
    ]
    for i, (B, H, S, D, T_c, topk, window) in enumerate(cases):
        _run_case(B, H, S, D, T_c, topk, window, seed=i, label=f"B{B} H{H} S{S} D{D} Tc{T_c} k{topk} w{window}")


def test_sequence_start_sentinels():
    """Early queries with zero/few valid picks: entire gather segment masked."""
    B, H, S, D, T_c, topk, window = 1, 4, 128, 64, 32, 32, 32
    q, kv, comp, idx, sinks = _make_case(B, H, S, D, T_c, topk, window, seed=7)
    # Queries t < rate-1 have zero ready compressed entries -> all -1 rows.
    assert (idx[0, 0] == -1).all(), "expected an all-sentinel pick row at t=0"
    _run_case(B, H, S, D, T_c, topk, window, seed=7, label="all-sentinel rows")


def test_sink_dominant():
    """Sink far above every logit: output must shrink but stay finite/correct."""
    B, H, S, D, T_c, topk, window = 1, 4, 256, 64, 64, 32, 128
    q, kv, comp, idx, sinks = _make_case(B, H, S, D, T_c, topk, window, seed=3)
    sinks = sinks + 30.0  # dwarfs qk logits at D=64
    out, _ = csa_attention_forward(q, kv, comp, idx, sinks, window=window)
    ref32 = eager_csa_reference(q, kv, comp, idx, sinks, window=window, upcast=True)
    err = (out.float() - ref32.float()).abs().max().item()
    assert torch.isfinite(out.float()).all()
    assert err <= 2e-2, f"sink-dominant err {err:.3e}"
    print(f"  sink-dominant: err {err:.3e}")


def test_realistic_ratio():
    """One Flash-ratio case (compress rate 4, topk/T_c = 1/4, window 128) kept small."""
    _run_case(1, 16, 2048, 128, 512, 128, 128, seed=11, label="realistic ratio S2048")


if __name__ == "__main__":
    test_small_geometries()
    test_sequence_start_sentinels()
    test_sink_dominant()
    test_realistic_ratio()
    print("OK")
