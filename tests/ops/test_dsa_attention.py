"""Unit tests for the CuTile CSA gather-attention forward + backward (Kernels B/C).

Tolerance-based (design doc §6.1): a fused exp2 online softmax cannot bit-match
eager's materialized bf16 softmax, so the bar is (a) max error vs an fp32 eager
reference no worse than ~2x the gap eager's own bf16 softmax shows vs that same
fp32 reference, with an absolute 2e-2 ceiling at bf16 scale, and (b) strict
run-to-run bit-determinism of our kernels. The backward applies the same
per-tensor bar to every gradient (dq, d_kv window, d_compressed_kv, d_sink)
against torch.autograd through the fp32 eager reference.
"""

import torch

from bastile.ops.dsa_attention import csa_attention, csa_attention_forward, eager_csa_reference
from bastile.ops.moe.routing import build_routing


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


# ---------------------------------------------------------------------------
# Stage 2: backward
# ---------------------------------------------------------------------------


def _autograd_grads(q, kv, comp, idx, sinks, window, dout, fp32):
    """Grads of the eager reference via torch.autograd (fp32 or bf16 leaves)."""
    if fp32:
        qq, kk, cc, ss = (x.detach().float().requires_grad_(True) for x in (q, kv, comp, sinks))
    else:
        qq, kk, cc, ss = (x.detach().clone().requires_grad_(True) for x in (q, kv, comp, sinks))
    out = eager_csa_reference(qq, kk, cc, idx, ss, window=window, upcast=fp32)
    out.backward(dout.to(out.dtype))
    return qq.grad, kk.grad, cc.grad, ss.grad


def _kernel_grads(q, kv, comp, idx, sinks, window, dout):
    qq, kk, cc = (x.detach().clone().requires_grad_(True) for x in (q, kv, comp))
    ss = sinks.detach().clone().requires_grad_(True)
    out = csa_attention(qq, kk, cc, idx, ss, window=window)
    out.backward(dout.to(out.dtype))
    return out, (qq.grad, kk.grad, cc.grad, ss.grad)


def _run_backward_case(B, H, S, D, T_c, topk, window, seed=0, label="", idx_override=None):
    q, kv, comp, idx, sinks = _make_case(B, H, S, D, T_c, topk, window, seed=seed)
    if idx_override is not None:
        idx = idx_override(idx)
    gen = torch.Generator(device="cuda").manual_seed(seed + 100)
    dout = torch.randn(B, S, H, D, device="cuda", dtype=torch.float32, generator=gen)

    ref32 = _autograd_grads(q, kv, comp, idx, sinks, window, dout, fp32=True)
    ref16 = _autograd_grads(q, kv, comp, idx, sinks, window, dout, fp32=False)
    out, grads = _kernel_grads(q, kv, comp, idx, sinks, window, dout)

    for name, ker, r32, r16 in zip(("dq", "d_kv", "d_comp", "d_sink"), grads, ref32, ref16):
        err = (ker.float() - r32.float()).abs().max().item()
        gap = (r16.float() - r32.float()).abs().max().item()
        bar = max(2.0 * gap, 2e-2)
        assert err <= bar, f"{label}/{name}: err {err:.3e} > bar {bar:.3e} (eager bf16 gap {gap:.3e})"
        print(f"  {label}/{name}: err {err:.3e} (eager bf16 gap {gap:.3e}, bar {bar:.3e})")

    # Bit-determinism of every grad (and the forward output) across runs.
    out2, grads2 = _kernel_grads(q, kv, comp, idx, sinks, window, dout)
    assert torch.equal(out, out2), f"{label}: forward not bit-deterministic"
    for name, a, b in zip(("dq", "d_kv", "d_comp", "d_sink"), grads, grads2):
        assert torch.equal(a, b), f"{label}/{name}: grad not bit-deterministic"
    return idx, grads


def test_backward_grads():
    """All grads vs torch.autograd on the fp32 eager reference (Stage-1 shapes)."""
    _run_backward_case(1, 4, 256, 64, 64, 32, 128, seed=0, label="bwd B1 H4 S256 D64")
    _run_backward_case(2, 4, 320, 64, 80, 48, 64, seed=2, label="bwd B2 H4 S320 D64 ragged")


def test_backward_sentinels_and_unpicked_entries():
    """All-sentinel pick rows are handled and never-picked entries get EXACT zero grads."""
    B, H, S, D, T_c, topk, window = 1, 4, 128, 64, 32, 32, 32

    def drop_entry(idx, e0=T_c - 1):
        # Remove every pick of entry e0, keeping the -1 sentinels a suffix
        # (stable sort by is-sentinel preserves the valid picks' order).
        vals = torch.where(idx == e0, torch.full_like(idx, -1), idx)
        order = torch.argsort((vals < 0).int(), dim=-1, stable=True)
        return torch.gather(vals, -1, order)

    q, kv, comp, idx, sinks = _make_case(B, H, S, D, T_c, topk, window, seed=7)
    assert (idx[0, 0] == -1).all(), "expected an all-sentinel pick row at t=0"
    idx, grads = _run_backward_case(
        B, H, S, D, T_c, topk, window, seed=7, label="bwd all-sentinel", idx_override=drop_entry
    )
    assert not (idx == T_c - 1).any()
    d_comp = grads[2].reshape(B, T_c, D)
    assert (d_comp[0, T_c - 1] == 0).all(), "never-picked entry must get an exactly-zero gradient"
    picked = torch.zeros(T_c, dtype=torch.bool, device="cuda")
    picked[idx[idx >= 0].long()] = True
    assert (d_comp[0, ~picked] == 0).all(), "all unpicked entries must get exactly-zero gradients"


def test_build_routing_2048_bins():
    """Smoke the dKV routing sort at T_c-scale bin counts (design-doc risk #2)."""
    T, K, E = 512, 64, 2048
    gen = torch.Generator(device="cuda").manual_seed(5)
    idx = torch.randint(0, E, (T, K), device="cuda", dtype=torch.int32, generator=gen)
    sentinel = torch.rand(T, K, device="cuda", generator=gen) < 0.1
    idx = torch.where(sentinel, torch.full_like(idx, E), idx)  # routing's EP sentinel

    plan = build_routing(idx, E, tile_m=64)
    plan2 = build_routing(idx, E, tile_m=64)

    ids = idx.reshape(-1).long()
    counts_ref = torch.bincount(ids[ids < E], minlength=E)
    offs = plan.offsets.long()
    counts = torch.diff(offs, prepend=torch.zeros(1, device="cuda", dtype=torch.long))
    assert torch.equal(counts, counts_ref), "2048-bin histogram mismatch"

    base = torch.cat([torch.zeros(1, device="cuda", dtype=torch.long), plan.offsets_padded.long()[:-1]])
    perm = plan.perm.long()
    for e in torch.nonzero(counts_ref).flatten()[::173]:
        seg = perm[base[e] : base[e] + counts_ref[e]]
        assert (ids[seg] == e.item()).all() and (seg[1:] > seg[:-1]).all(), f"group {e.item()} not stable entry-major"
    valid_slots = plan.perm >= 0
    assert torch.equal(plan.row_src[valid_slots], plan.perm[valid_slots] // K)
    assert torch.equal(plan.perm, plan2.perm) and torch.equal(plan.offsets_padded, plan2.offsets_padded), (
        "routing @ 2048 bins not bit-deterministic"
    )
    print(f"  routing @ 2048 bins: OK (pairs={T * K}, s_pad={plan.s_pad})")


if __name__ == "__main__":
    test_small_geometries()
    test_sequence_start_sentinels()
    test_sink_dominant()
    test_realistic_ratio()
    test_backward_grads()
    test_backward_sentinels_and_unpicked_entries()
    test_build_routing_2048_bins()
    print("OK")
