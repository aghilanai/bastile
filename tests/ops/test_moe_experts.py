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


def _reference_fp32(hidden, index, weights, gate_up, down, grad_out, num_experts=NUM_EXPERTS, limit=None):
    """Deterministic fp32 eager reference with autograd, sentinel-aware.

    ``limit`` enables DeepSeek-V4's clamped SwiGLU (gate.clamp(max=limit),
    up.clamp(-limit, limit)) with torch.clamp's own autograd semantics.
    """
    hs = hidden.detach().float().requires_grad_(True)
    w = weights.detach().float().requires_grad_(True)
    gu = gate_up.detach().float().requires_grad_(True)
    dn = down.detach().float().requires_grad_(True)
    num_tokens, top_k = index.shape
    hidden_dim = hidden.shape[1]

    contrib = torch.zeros(num_tokens, top_k, hidden_dim, device="cuda", dtype=torch.float32)
    for e in index.unique().tolist():
        if e >= num_experts:
            continue  # EP sentinel: contributes exactly zero
        tok, slot = (index == e).nonzero(as_tuple=True)
        x = hs[tok]
        gate, up = (x @ gu[e].T).chunk(2, dim=-1)
        if limit is not None:
            gate = gate.clamp(max=limit)
            up = up.clamp(min=-limit, max=limit)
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


# ---------------------------------------------------------------------------
# DeepSeek-V4-Flash geometry: clamped SwiGLU (swiglu_limit = 10.0)
# ---------------------------------------------------------------------------
DSV4_HIDDEN = 4096
DSV4_INTER = 2048
DSV4_EXPERTS = 256
DSV4_TOP_K = 6
DSV4_LIMIT = 10.0
DSV4_ROUTED_SCALING = 1.5
# With 0.02-std weights and unit-std inputs the gate/up pre-activations have
# std ~= 0.02 * sqrt(4096) = 1.28 and NOTHING ever crosses +-10 — the clamp
# test would be vacuous. Scaling the hidden states by 8 puts the pre-act std
# at ~10, so a large measurable fraction of gate/up rows clamps.
DSV4_HIDDEN_SCALE = 8.0


def _build_dsv4_experts(seed=0):
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts

    torch.manual_seed(seed)
    cfg = DeepseekV4Config(num_hidden_layers=2)  # geometry fields are all defaults (H=4096, I=2048, E=256, k=6)
    assert cfg.hidden_size == DSV4_HIDDEN and cfg.moe_intermediate_size == DSV4_INTER
    assert cfg.n_routed_experts == DSV4_EXPERTS and cfg.num_experts_per_tok == DSV4_TOP_K
    assert cfg.swiglu_limit == DSV4_LIMIT and cfg.routed_scaling_factor == DSV4_ROUTED_SCALING
    experts = DeepseekV4Experts(cfg).to(device="cuda", dtype=torch.bfloat16)
    experts.config._experts_implementation = "grouped_mm"
    with torch.no_grad():
        experts.gate_up_proj.normal_(0, 0.02)
        experts.down_proj.normal_(0, 0.02)
    return experts


def _make_dsv4_routing(num_tokens, seed=0):
    """(index, weights) the way DeepseekV4TopKRouter produces them:
    sqrtsoftplus scores -> top-6 -> normalize to sum 1 -> * routed_scaling_factor."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(num_tokens, DSV4_EXPERTS, device="cuda", dtype=torch.float32, generator=gen)
    scores = torch.nn.functional.softplus(logits).sqrt()
    index = torch.topk(scores, DSV4_TOP_K, dim=-1, sorted=False).indices
    weights = scores.gather(1, index)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * DSV4_ROUTED_SCALING
    return index.contiguous(), weights.to(torch.bfloat16).contiguous()


def _dsv4_clamped_fraction(hidden, index, gate_up):
    """Fraction of gate (resp. up) pre-activations beyond the clamp bound."""
    n_gate = n_up = n = 0
    with torch.no_grad():
        for e in index.unique().tolist():
            tok, _ = (index == e).nonzero(as_tuple=True)
            gate, up = torch.nn.functional.linear(hidden[tok], gate_up[e]).chunk(2, dim=-1)
            n_gate += (gate > DSV4_LIMIT).sum().item()
            n_up += (up.abs() > DSV4_LIMIT).sum().item()
            n += gate.numel()
    return n_gate / n, n_up / n


def _dsv4_case(num_tokens, label, seed=0, recompute=None):
    from bastile.ops.moe import moe_experts

    experts = _build_dsv4_experts(seed=seed)
    torch.manual_seed(seed + 1)
    hidden = (DSV4_HIDDEN_SCALE * torch.randn(num_tokens, DSV4_HIDDEN, device="cuda")).to(torch.bfloat16)
    index, weights = _make_dsv4_routing(num_tokens, seed=seed)
    grad_out = torch.randn(num_tokens, DSV4_HIDDEN, device="cuda", dtype=torch.bfloat16)

    frac_gate, frac_up = _dsv4_clamped_fraction(hidden, index, experts.gate_up_proj)
    assert frac_gate > 0.02 and frac_up > 0.02, (
        f"{label}: clamp test is vacuous (clamped fraction gate {frac_gate:.4f}, up {frac_up:.4f})"
    )

    ours = _run(
        lambda h, w: moe_experts(
            h, index, w, experts.gate_up_proj, experts.down_proj, DSV4_EXPERTS,
            recompute=recompute, swiglu_limit=DSV4_LIMIT,
        ),
        hidden,
        weights,
        experts,
        grad_out,
    )
    theirs = _run(lambda h, w: experts(h, index, w), hidden, weights, experts, grad_out)
    ref = _reference_fp32(
        hidden, index, weights, experts.gate_up_proj, experts.down_proj, grad_out,
        num_experts=DSV4_EXPERTS, limit=DSV4_LIMIT,
    )
    _compare_against_reference(ours, theirs, ref, label)
    print(f"  {label} (clamped frac: gate {frac_gate:.3f}, up {frac_up:.3f})")
    for name, o, t, r in zip(_NAMES, ours, theirs, ref):
        eo = (o.float() - r.float()).abs().max().item()
        et = (t.float() - r.float()).abs().max().item()
        print(f"    {name:10s} max err vs fp32 ref: bastile {eo:.3e} | upstream {et:.3e}")
    return experts, hidden, index, weights, grad_out, ours


def test_dsv4_clamped_matches_grouped_mm():
    """DSv4 geometry (H=4096, I=2048, E=256, top-6, weights sum to 1.5/token):
    fwd + all 4 grads vs the upstream grouped_mm path on a real DeepseekV4Experts
    module (its _apply_gate clamp is the reference), with a verified nonzero
    fraction of gate/up pre-activations beyond +-10."""
    for num_tokens in (512, 2048):
        _dsv4_case(num_tokens, f"DSv4 T={num_tokens}: clamped fwd + all 4 grads match grouped_mm", seed=num_tokens)


def test_dsv4_deterministic_and_recompute():
    """With the clamp active: bit-determinism across runs AND recompute-mode
    bit-identity (the recompute replay must re-apply the same limit)."""
    from bastile.ops.moe import moe_experts

    experts = _build_dsv4_experts(seed=21)
    num_tokens = 1024
    torch.manual_seed(22)
    hidden = (DSV4_HIDDEN_SCALE * torch.randn(num_tokens, DSV4_HIDDEN, device="cuda")).to(torch.bfloat16)
    index, weights = _make_dsv4_routing(num_tokens, seed=22)
    grad_out = torch.randn(num_tokens, DSV4_HIDDEN, device="cuda", dtype=torch.bfloat16)
    frac_gate, frac_up = _dsv4_clamped_fraction(hidden, index, experts.gate_up_proj)
    assert frac_gate > 0.02 and frac_up > 0.02, "determinism test would not exercise the clamp"

    runs = {}
    for mode in (False, True):
        runs[mode] = _run(
            lambda h, w, m=mode: moe_experts(
                h, index, w, experts.gate_up_proj, experts.down_proj, DSV4_EXPERTS,
                recompute=m, swiglu_limit=DSV4_LIMIT,
            ),
            hidden,
            weights,
            experts,
            grad_out,
        )
    for name, a, b in zip(_NAMES, runs[False], runs[True]):
        assert torch.equal(a, b), f"DSv4: {name} differs between recompute modes with the limit active"
    print("  DSv4 T=1024: fwd + all 4 grads bit-identical across recompute modes (limit active)")

    fn = lambda h, w: moe_experts(  # noqa: E731
        h, index, w, experts.gate_up_proj, experts.down_proj, DSV4_EXPERTS, recompute=False, swiglu_limit=DSV4_LIMIT
    )
    first = _run(fn, hidden, weights, experts, grad_out)
    for i in range(3):
        again = _run(fn, hidden, weights, experts, grad_out)
        for name, a, b in zip(_NAMES, first, again):
            assert torch.equal(a, b), f"DSv4 run {i}: {name} is not bit-identical"
    print("  DSv4 T=1024: forward output and all grads bit-identical over 4 runs")


def test_swiglu_clamp_boundary_convention():
    """Direct unit test of the _swiglu_bwd clamp masks at the EXACT boundary.

    torch.clamp's autograd convention (verified against autograd): the gradient
    passes where the input equals the bound and is zero strictly beyond it.
    Feeds the kernel crafted pre-activations at 10.0 / nextafter(10) / -10.0 /
    below and checks the zero pattern of d_gate / d_up plus the values against
    an explicit fp32 formula reference.
    """
    import cuda.tile as ct

    from bastile.ops.moe.experts import _SWI_TM, _SWI_TN, _swiglu_bwd

    inter = DSV4_INTER
    s_pad = _SWI_TM
    limit = DSV4_LIMIT
    torch.manual_seed(33)
    # bf16-exact probe values around both bounds (10.0 and the bf16 neighbors).
    probes = torch.tensor(
        [10.0, 10.0625, 9.9375, -10.0, -10.0625, -9.9375, 0.5, -0.5, 25.0, -25.0], device="cuda"
    ).to(torch.bfloat16)
    gateup = probes[torch.randint(0, probes.numel(), (s_pad, 2 * inter), device="cuda")].contiguous()
    d_inter = torch.randn(s_pad, inter, device="cuda").to(torch.bfloat16).contiguous()
    d_gateup = torch.empty(s_pad, 2 * inter, device="cuda", dtype=torch.bfloat16)

    ct.launch(
        torch.cuda.current_stream(),
        (s_pad // _SWI_TM, 2 * (inter // _SWI_TN)),
        _swiglu_bwd,
        (d_inter, gateup, d_gateup, inter // _SWI_TN, _SWI_TM, _SWI_TN, 1, limit),
    )

    # Autograd reference in fp32 over the same bf16 inputs.
    g = gateup[:, :inter].float().requires_grad_(True)
    u = gateup[:, inter:].float().requires_grad_(True)
    ref_inter = torch.nn.functional.silu(g.clamp(max=limit)) * u.clamp(min=-limit, max=limit)
    ref_inter.backward(d_inter.float())

    d_gate, d_up = d_gateup[:, :inter].float(), d_gateup[:, inter:].float()
    # Elementwise: our output is bf16, so allow bf16 rounding (~0.4% relative).
    assert ((d_gate - g.grad).abs() <= 2e-2 * g.grad.abs() + 2e-2).all(), (
        "d_gate deviates from torch.clamp autograd reference"
    )
    assert ((d_up - u.grad).abs() <= 2e-2 * u.grad.abs() + 2e-2).all(), (
        "d_up deviates from torch.clamp autograd reference"
    )
    # Exact zero pattern at and beyond the boundary (di is nonzero a.s.).
    graw, uraw = gateup[:, :inter].float(), gateup[:, inter:].float()
    assert (d_gate[graw > limit] == 0).all(), "gradient leaked past gate clamp bound"
    assert (d_up[uraw.abs() > limit] == 0).all(), "gradient leaked past up clamp bound"
    at_bound = graw == limit
    assert at_bound.any() and (g.grad[at_bound] != 0).any()
    assert torch.equal(d_gate[at_bound] == 0, g.grad[at_bound] == 0), "boundary convention mismatch (gate)"
    at_bound_u = uraw.abs() == limit
    assert at_bound_u.any()
    assert torch.equal(d_up[at_bound_u] == 0, u.grad[at_bound_u] == 0), "boundary convention mismatch (up)"
    print("  _swiglu_bwd clamp masks match torch.clamp autograd exactly at the +-10 boundary")


def run_all():
    print("=" * 60)
    print("MoE Experts Tests")
    print("=" * 60)
    test_matches_grouped_mm()
    test_expert_parallel_sentinels()
    test_empty_experts()
    test_deterministic()
    test_recompute_bit_identical()
    test_swiglu_clamp_boundary_convention()
    test_dsv4_clamped_matches_grouped_mm()
    test_dsv4_deterministic_and_recompute()
    print("All MoE experts tests passed\n")


if __name__ == "__main__":
    run_all()
