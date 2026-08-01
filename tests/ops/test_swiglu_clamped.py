"""
Unit tests for the clamped CuTile SwiGLU (DeepSeek-V4 variant).

Covers:
- kernel fwd/bwd vs torch autograd reference (fp32, exact clamp semantics,
  including inputs exactly at the clamp boundary),
- CuTileClampedSwiGLUMLP vs the real transformers DeepseekV4MLP fwd+bwd in
  bf16 with inputs scaled so a meaningful fraction of preactivations clamp,
- no-limit regression: swiglu(g, u) and swiglu(g, u, 0.0) keep the original
  unclamped behavior byte-identical to the limit=None path.
"""

import torch

SEED = 42
LIMIT = 10.0


def _reference_clamped_swiglu(gate, up, limit):
    """Eager DeepseekV4MLP elementwise portion (torch autograd reference)."""
    g = gate.clamp(max=limit)
    u = up.clamp(min=-limit, max=limit)
    return torch.nn.functional.silu(g) * u


def test_forward_matches_reference_fp32():
    from bastile.ops.swiglu import swiglu

    torch.manual_seed(SEED)
    limit = 2.0
    gate = torch.randn(4, 64, 512, device="cuda", dtype=torch.float32) * 3.0
    up = torch.randn(4, 64, 512, device="cuda", dtype=torch.float32) * 3.0

    clamped_frac = ((gate > limit).float().mean() + (up.abs() > limit).float().mean()).item() / 2
    assert clamped_frac > 0.05, f"test inputs barely clamp ({clamped_frac:.3f}); scale them up"

    out_ref = _reference_clamped_swiglu(gate, up, limit)
    out = swiglu(gate, up, limit)
    torch.testing.assert_close(out, out_ref, rtol=1e-3, atol=1e-3)
    print(f"✓ clamped SwiGLU forward matches reference (clamped fraction {clamped_frac:.1%})")


def test_backward_matches_autograd_including_boundary():
    """Backward must match torch.clamp autograd exactly, incl. x == limit.

    torch.clamp passes gradient where the input is INSIDE the range, boundary
    inclusive. Plant values exactly at +limit/-limit and just outside to pin
    the boundary behavior.
    """
    from bastile.ops.swiglu import swiglu

    torch.manual_seed(SEED + 1)
    limit = 2.0
    gate = torch.randn(2, 32, 256, device="cuda", dtype=torch.float32) * 3.0
    up = torch.randn(2, 32, 256, device="cuda", dtype=torch.float32) * 3.0
    # Exact boundary and just-outside values.
    gate.view(-1)[:4] = torch.tensor([limit, -limit, limit + 1e-3, -limit - 1e-3], device="cuda")
    up.view(-1)[:4] = torch.tensor([limit, -limit, limit + 1e-3, -limit - 1e-3], device="cuda")

    gate_ct = gate.clone().requires_grad_(True)
    up_ct = up.clone().requires_grad_(True)
    dy = torch.randn_like(gate)
    swiglu(gate_ct, up_ct, limit).backward(dy)

    gate_ref = gate.clone().requires_grad_(True)
    up_ref = up.clone().requires_grad_(True)
    _reference_clamped_swiglu(gate_ref, up_ref, limit).backward(dy)

    torch.testing.assert_close(gate_ct.grad, gate_ref.grad, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(up_ct.grad, up_ref.grad, rtol=1e-3, atol=1e-4)

    # Boundary semantics are exact (masks, not approximations): where the ref
    # grad is exactly zero (clamped-out region), ours must be exactly zero.
    assert torch.equal(gate_ct.grad == 0, gate_ref.grad == 0), "gate grad zero-mask differs from torch.clamp autograd"
    assert torch.equal(up_ct.grad == 0, up_ref.grad == 0), "up grad zero-mask differs from torch.clamp autograd"
    print("✓ clamped SwiGLU backward matches torch.clamp autograd (boundary inclusive)")


def test_mlp_matches_deepseek_v4_mlp_bf16():
    """CuTileClampedSwiGLUMLP fwd+bwd vs transformers DeepseekV4MLP in bf16."""
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4MLP

    from bastile.ops.swiglu import CuTileClampedSwiGLUMLP

    config = DeepseekV4Config(
        hidden_size=256,
        moe_intermediate_size=512,
        num_hidden_layers=2,
        vocab_size=1024,
        swiglu_limit=0.5,  # low limit so random-ish preactivations actually clamp
    )
    assert config.mlp_bias is False  # Flash config value; Linears would carry it if True

    torch.manual_seed(SEED + 2)
    ref = DeepseekV4MLP(config).to(device="cuda", dtype=torch.bfloat16)
    mlp = CuTileClampedSwiGLUMLP(config).to(device="cuda", dtype=torch.bfloat16)
    mlp.load_state_dict(ref.state_dict())
    assert mlp.limit == config.swiglu_limit

    torch.manual_seed(SEED + 3)
    x = torch.randn(8, 128, config.hidden_size, device="cuda", dtype=torch.bfloat16)

    # Verify the clamp actually fires at this scale.
    with torch.no_grad():
        gate_pre = ref.gate_proj(x).float()
        up_pre = ref.up_proj(x).float()
        frac = (
            (gate_pre > config.swiglu_limit).float().mean() + (up_pre.abs() > config.swiglu_limit).float().mean()
        ).item() / 2
    assert frac > 0.05, f"clamped fraction too low ({frac:.3f}) — raise input scale or lower limit"

    x_ref = x.clone().requires_grad_(True)
    x_ct = x.clone().requires_grad_(True)
    dy = torch.randn(8, 128, config.hidden_size, device="cuda", dtype=torch.bfloat16)

    out_ref = ref(x_ref)
    out_ref.backward(dy)
    out_ct = mlp(x_ct)
    out_ct.backward(dy)

    torch.testing.assert_close(out_ct, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x_ct.grad, x_ref.grad, rtol=2e-2, atol=2e-2)
    for name in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
        g_ref = dict(ref.named_parameters())[name].grad
        g_ct = dict(mlp.named_parameters())[name].grad
        # Weight grads accumulate over 1024 tokens in bf16 GEMMs; a handful of
        # elements land ~1.5 bf16 ulps apart, hence the slightly looser atol.
        torch.testing.assert_close(g_ct, g_ref, rtol=5e-2, atol=4e-2, msg=lambda m, n=name: f"{n}: {m}")
    print(f"✓ CuTileClampedSwiGLUMLP matches DeepseekV4MLP fwd+bwd in bf16 (clamped fraction {frac:.1%})")


def test_no_limit_regression():
    """limit=None and limit=0.0 must keep the original unclamped behavior."""
    from bastile.ops.swiglu import SwiGLUFunction, swiglu

    torch.manual_seed(SEED + 4)
    gate = torch.randn(4, 64, 512, device="cuda", dtype=torch.bfloat16) * 5.0
    up = torch.randn(4, 64, 512, device="cuda", dtype=torch.bfloat16) * 5.0

    out_two_arg = SwiGLUFunction.apply(gate, up)  # legacy 2-arg call path
    out_none = swiglu(gate, up, None)
    out_zero = swiglu(gate, up, 0.0)
    assert torch.equal(out_two_arg, out_none), "2-arg call differs from limit=None"
    assert torch.equal(out_none, out_zero), "limit=0.0 must mean disabled"

    ref = torch.nn.functional.silu(gate.float()) * up.float()
    torch.testing.assert_close(out_none.float(), ref, rtol=1e-2, atol=1e-2)

    # Backward regression: unclamped grads still match torch.
    g1 = gate.clone().float().requires_grad_(True)
    u1 = up.clone().float().requires_grad_(True)
    dy = torch.randn_like(g1)
    swiglu(g1, u1).backward(dy)
    g2 = gate.clone().float().requires_grad_(True)
    u2 = up.clone().float().requires_grad_(True)
    (torch.nn.functional.silu(g2) * u2).backward(dy)
    torch.testing.assert_close(g1.grad, g2.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(u1.grad, u2.grad, rtol=1e-2, atol=1e-2)
    print("✓ no-limit path unchanged (None == 0.0 == legacy 2-arg)")


def run_all():
    print("=" * 60)
    print("Clamped SwiGLU Tests (DeepSeek-V4)")
    print("=" * 60)
    test_forward_matches_reference_fp32()
    test_backward_matches_autograd_including_boundary()
    test_mlp_matches_deepseek_v4_mlp_bf16()
    test_no_limit_regression()
    print("✓ All clamped SwiGLU tests passed\n")


if __name__ == "__main__":
    run_all()
