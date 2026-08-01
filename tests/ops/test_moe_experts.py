"""Unit tests for the fused CuTile MoE expert kernels (forward + backward).

Every case is checked against the upstream ``grouped_mm`` experts path run on
identical inputs, and both implementations are additionally scored against an
fp32 eager reference so bf16 rounding noise cannot mask a real defect: the
fused kernels must not be meaningfully less accurate than upstream.
"""

import torch

# North-Mini-Code-1.0 MoE geometry (matches tests/benchmarks/kernel/moe_experts.py).
HIDDEN = 2048
INTERMEDIATE = 768
NUM_EXPERTS = 128
TOP_K = 8


def _build_experts(dtype=torch.bfloat16, seed=0):
    from transformers.models.cohere2_moe.configuration_cohere2_moe import Cohere2MoeConfig
    from transformers.models.cohere2_moe.modeling_cohere2_moe import Cohere2MoeExperts

    torch.manual_seed(seed)
    cfg = Cohere2MoeConfig(
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=TOP_K,
    )
    experts = Cohere2MoeExperts(cfg).to(device="cuda", dtype=dtype)
    experts.config._experts_implementation = "grouped_mm"
    with torch.no_grad():
        experts.gate_up_proj.normal_(0, 0.02)
        experts.down_proj.normal_(0, 0.02)
    return experts


def _make_routing(num_tokens, seed=0, sentinel_frac=0.0, active_experts=None):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(num_tokens, NUM_EXPERTS, device="cuda", dtype=torch.float32, generator=gen)
    if active_experts is not None:
        mask = torch.full((NUM_EXPERTS,), float("-inf"), device="cuda")
        mask[active_experts] = 0.0
        logits = logits + mask
    scores, index = torch.topk(logits, TOP_K, dim=-1)
    weights = torch.sigmoid(scores).to(torch.bfloat16)
    if sentinel_frac > 0.0:
        smask = torch.rand(index.shape, device="cuda", generator=gen) < sentinel_frac
        index[smask] = NUM_EXPERTS  # EP sentinel: expert owned by another rank
    return index.contiguous(), weights.contiguous()


def _run(fn, hidden, weights, experts, grad_out):
    """Run fn -> out, backward, and return (out, d_hidden, d_weights, d_gate_up, d_down)."""
    hidden = hidden.detach().clone().requires_grad_(True)
    weights = weights.detach().clone().requires_grad_(True)
    experts.gate_up_proj.grad = None
    experts.down_proj.grad = None
    out = fn(hidden, weights)
    out.backward(grad_out)
    return (
        out.detach(),
        hidden.grad.detach().clone(),
        weights.grad.detach().clone(),
        experts.gate_up_proj.grad.detach().clone(),
        experts.down_proj.grad.detach().clone(),
    )


def _reference_fp32(hidden, index, weights, gate_up, down, grad_out):
    """Deterministic fp32 eager reference with autograd, sentinel-aware."""
    hs = hidden.detach().float().requires_grad_(True)
    w = weights.detach().float().requires_grad_(True)
    gu = gate_up.detach().float().requires_grad_(True)
    dn = down.detach().float().requires_grad_(True)
    num_tokens, top_k = index.shape

    contrib = torch.zeros(num_tokens, top_k, HIDDEN, device="cuda", dtype=torch.float32)
    for e in index.unique().tolist():
        if e >= NUM_EXPERTS:
            continue  # EP sentinel: contributes exactly zero
        tok, slot = (index == e).nonzero(as_tuple=True)
        x = hs[tok]
        gate, up = (x @ gu[e].T).chunk(2, dim=-1)
        inter = torch.nn.functional.silu(gate) * up
        contrib[tok, slot] = w[tok, slot, None] * (inter @ dn[e].T)
    out = contrib.sum(1)
    out.backward(grad_out.float())
    return (out.detach(), hs.grad, w.grad, gu.grad, dn.grad)


_NAMES = ("fwd", "d_hidden", "d_weights", "d_gate_up", "d_down")


def _compare_against_reference(ours, theirs, ref, label):
    """Both impls vs the fp32 reference: ours must not be meaningfully worse."""
    for name, o, t, r in zip(_NAMES, ours, theirs, ref):
        o, t, r = o.float(), t.float(), r.float()
        err_o = (o - r).abs()
        err_t = (t - r).abs()
        rms_o = err_o.square().mean().sqrt().item()
        rms_t = err_t.square().mean().sqrt().item()
        floor = 1e-6 * r.abs().max().item() + 1e-9
        assert rms_o <= 1.5 * rms_t + floor, f"{label}/{name}: bastile rms err {rms_o:.3e} > 1.5x upstream {rms_t:.3e}"
        assert err_o.max().item() <= 2.0 * err_t.max().item() + floor, (
            f"{label}/{name}: bastile max err {err_o.max().item():.3e} > 2x upstream {err_t.max().item():.3e}"
        )
        # And directly against each other with loose bf16 tolerances.
        scale = r.abs().max().item() + 1e-9
        assert (o - t).abs().max().item() <= 3e-2 * scale + 1e-4, (
            f"{label}/{name}: impls disagree beyond bf16 noise "
            f"(max |diff| {(o - t).abs().max().item():.3e}, scale {scale:.3e})"
        )


def _check_case(num_tokens, label, sentinel_frac=0.0, active_experts=None, seed=0):
    from bastile.ops.moe import moe_experts

    experts = _build_experts(seed=seed)
    torch.manual_seed(seed + 1)
    hidden = torch.randn(num_tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
    index, weights = _make_routing(num_tokens, seed=seed, sentinel_frac=sentinel_frac, active_experts=active_experts)
    grad_out = torch.randn(num_tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)

    ours = _run(
        lambda h, w: moe_experts(h, index, w, experts.gate_up_proj, experts.down_proj, NUM_EXPERTS),
        hidden,
        weights,
        experts,
        grad_out,
    )
    theirs = _run(lambda h, w: experts(h, index, w), hidden, weights, experts, grad_out)
    ref = _reference_fp32(hidden, index, weights, experts.gate_up_proj, experts.down_proj, grad_out)
    _compare_against_reference(ours, theirs, ref, label)
    print(f"  {label}")
    return ours, index, weights


def test_matches_grouped_mm():
    """Forward and all four grads across token counts, incl. a non-tile-multiple."""
    for num_tokens in (64, 100, 2048, 8192):
        _check_case(num_tokens, f"T={num_tokens}: fwd + d_hidden/d_weights/d_gate_up/d_down within bf16 noise")


def test_expert_parallel_sentinels():
    """Slots routed to expert id == num_experts contribute zero and get zero weight grad."""
    from bastile.ops.moe import moe_experts

    num_tokens = 512
    ours, index, _ = _check_case(num_tokens, "T=512 with 25% EP sentinels", sentinel_frac=0.25, seed=3)

    # The weight grad at sentinel slots must be exactly zero.
    d_weights = ours[2]
    smask = index == NUM_EXPERTS
    assert smask.any(), "test routing produced no sentinels"
    assert (d_weights[smask] == 0).all(), "sentinel slots received a nonzero routing-weight grad"

    # A token routed entirely to sentinels must produce exactly zero output and d_hidden.
    experts = _build_experts(seed=3)
    hidden = torch.randn(num_tokens, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    index2, weights2 = _make_routing(num_tokens, seed=4)
    index2[0, :] = NUM_EXPERTS
    out = moe_experts(hidden, index2, weights2, experts.gate_up_proj, experts.down_proj, NUM_EXPERTS)
    out.backward(torch.ones_like(out))
    assert (out[0] == 0).all(), "all-sentinel token produced nonzero output"
    assert (hidden.grad[0] == 0).all(), "all-sentinel token received nonzero d_hidden"
    print("  all-sentinel token yields exactly zero output and d_hidden")


def test_empty_experts():
    """Routing that leaves most experts with zero tokens must still be exact."""
    _check_case(513, "T=513, all traffic on experts 0-2 (125 empty)", active_experts=[0, 1, 2], seed=5)
    _check_case(256, "T=256, only the last expert", active_experts=[NUM_EXPERTS - 1], seed=6)


def test_deterministic():
    """Two identical runs must be bit-identical: forward output and every grad."""
    from bastile.ops.moe import moe_experts

    experts = _build_experts(seed=7)
    num_tokens = 2048
    torch.manual_seed(8)
    hidden = torch.randn(num_tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
    index, weights = _make_routing(num_tokens, seed=8, sentinel_frac=0.05)
    grad_out = torch.randn(num_tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)

    fn = lambda h, w: moe_experts(h, index, w, experts.gate_up_proj, experts.down_proj, NUM_EXPERTS)  # noqa: E731
    first = _run(fn, hidden, weights, experts, grad_out)
    for i in range(5):
        again = _run(fn, hidden, weights, experts, grad_out)
        for name, a, b in zip(_NAMES, first, again):
            assert torch.equal(a, b), f"run {i}: {name} is not bit-identical"
    print("  forward output and all grads bit-identical over 6 runs")


def test_recompute_bit_identical():
    """Recompute mode must produce BIT-IDENTICAL grads to the saving mode.

    Every forward kernel is deterministic and the autotune choice is cached,
    so re-running F1 -> SW -> F2 in backward rebuilds the exact same buffers:
    torch.equal must hold for the output and all four gradients.
    """
    from bastile.ops.moe import moe_experts, set_recompute_policy

    for num_tokens, sentinel_frac in ((100, 0.0), (2048, 0.05), (8192, 0.0)):
        experts = _build_experts(seed=11)
        torch.manual_seed(12)
        hidden = torch.randn(num_tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
        index, weights = _make_routing(num_tokens, seed=12, sentinel_frac=sentinel_frac)
        grad_out = torch.randn(num_tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)

        runs = {}
        for mode in (False, True):
            runs[mode] = _run(
                lambda h, w, m=mode: moe_experts(
                    h, index, w, experts.gate_up_proj, experts.down_proj, NUM_EXPERTS, recompute=m
                ),
                hidden,
                weights,
                experts,
                grad_out,
            )
        for name, a, b in zip(_NAMES, runs[False], runs[True]):
            assert torch.equal(a, b), f"T={num_tokens}: {name} differs between recompute modes"
        print(f"  T={num_tokens}: fwd + all 4 grads bit-identical across recompute modes")

    # The module policy must drive the default (recompute=None) path too.
    experts = _build_experts(seed=11)
    torch.manual_seed(12)
    hidden = torch.randn(512, HIDDEN, device="cuda", dtype=torch.bfloat16)
    index, weights = _make_routing(512, seed=13)
    grad_out = torch.randn(512, HIDDEN, device="cuda", dtype=torch.bfloat16)
    fn = lambda h, w: moe_experts(h, index, w, experts.gate_up_proj, experts.down_proj, NUM_EXPERTS)  # noqa: E731
    set_recompute_policy(False)
    base = _run(fn, hidden, weights, experts, grad_out)
    try:
        set_recompute_policy(True)
        forced = _run(fn, hidden, weights, experts, grad_out)
    finally:
        set_recompute_policy("auto")
    for name, a, b in zip(_NAMES, base, forced):
        assert torch.equal(a, b), f"policy path: {name} differs between recompute modes"
    print("  module-level policy (set_recompute_policy) drives the default path, still bit-identical")


def run_all():
    print("=" * 60)
    print("MoE Experts Tests")
    print("=" * 60)
    test_matches_grouped_mm()
    test_expert_parallel_sentinels()
    test_empty_experts()
    test_deterministic()
    test_recompute_bit_identical()
    print("All MoE experts tests passed\n")


if __name__ == "__main__":
    run_all()
