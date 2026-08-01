"""
Unit tests for the CuTile fused DeepSeek-V4 Manifold-Constrained
Hyper-Connections (mHC).

Compares `fused_hyper_connection` / `fused_hc_combine` / `fused_hyper_head`
against the upstream transformers modules (DeepseekV4HyperConnection /
DeepseekV4HyperHead and the decoder layer's residual-combine expression) on
identical inputs: forward outputs and gradients for hidden_streams, fn, base
and scale. Both implementations compute in fp32, so fp32 tolerances are tight
(~1e-5 relative); bf16 inputs are checked at bf16 rounding level. Also checks
bit-exact determinism across runs.
"""

import torch

# Both compute in fp32; only summation order differs. Largest observed across
# the cases below is ~2.6e-5 relative (grad terms with heavy cancellation);
# typical values are ~1e-6.
FP32_RTOL = 5e-5
BF16_RTOL = 2e-2


class _HCConfig:
    """Just the attributes DeepseekV4HyperConnection/HyperHead read."""

    def __init__(self, hidden_size, hc_mult, hc_sinkhorn_iters):
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.hc_eps = 1e-6
        self.rms_norm_eps = 1e-6


def _assert_rel(name, actual, ref, rtol):
    err = (actual.float() - ref.float()).abs().max().item()
    scale = max(ref.float().abs().max().item(), 1e-3)
    assert err <= rtol * scale, f"{name}: max abs err {err:.3e} > {rtol:.0e} * scale {scale:.3e}"
    return err / scale


def _run_case(B, S, D, H, iters, dtype):
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4HyperConnection

    from bastile.ops.hyper_connection import fused_hyper_connection

    torch.manual_seed(1000 + B + S + D + H + iters)
    cfg = _HCConfig(D, H, iters)
    mod = DeepseekV4HyperConnection(cfg).to("cuda")
    with torch.no_grad():
        mod.fn.normal_(0, 0.02)
        mod.base.normal_(0, 0.5)
        mod.scale.copy_(torch.tensor([1.0, 0.9, 1.1]))

    x_ref = torch.randn(B, S, H, D, device="cuda", dtype=dtype).requires_grad_(True)
    x_fus = x_ref.detach().clone().requires_grad_(True)
    fn = mod.fn.detach().clone().requires_grad_(True)
    base = mod.base.detach().clone().requires_grad_(True)
    scale = mod.scale.detach().clone().requires_grad_(True)

    post_r, comb_r, col_r = mod(x_ref)
    post_f, comb_f, col_f = fused_hyper_connection(x_fus, fn, base, scale, H, iters, cfg.rms_norm_eps, cfg.hc_eps)

    # Backprop identical upstream gradients through all three outputs.
    gp = torch.randn_like(post_r)
    gc = torch.randn_like(comb_r)
    gl = torch.randn_like(col_r)
    ((post_r * gp).sum() + (comb_r * gc).sum() + (col_r.float() * gl.float()).sum()).backward()
    ((post_f * gp).sum() + (comb_f * gc).sum() + (col_f.float() * gl.float()).sum()).backward()

    rtol = FP32_RTOL if dtype == torch.float32 else BF16_RTOL
    worst = 0.0
    for name, a, b in [
        ("post", post_f, post_r),
        ("comb", comb_f, comb_r),
        ("collapsed", col_f, col_r),
        ("d_hidden_streams", x_fus.grad, x_ref.grad),
        ("d_fn", fn.grad, mod.fn.grad),
        ("d_base", base.grad, mod.base.grad),
        ("d_scale", scale.grad, mod.scale.grad),
    ]:
        # post/comb and the fp32 param grads stay tight even for bf16 inputs,
        # but use the dtype's tolerance uniformly for simplicity.
        worst = max(worst, _assert_rel(name, a, b, rtol))
    print(f"  ✓ B={B} S={S} D={D} H={H} iters={iters} {str(dtype).split('.')[-1]}: worst rel err {worst:.2e}")


def test_hyper_connection_matches_upstream():
    """fwd + all grads vs upstream DeepseekV4HyperConnection, fp32 tight.

    Small shapes only (test-runtime budget); the kernels are shape-generic,
    and the real D=4096 / S=8192 geometry is exercised by
    tests/benchmarks/kernel/hyper_connection.py.

    JIT-compile budget: chunk counts and Sinkhorn iterations are runtime
    kernel args, so D / iters variations below reuse binaries; distinct
    compiles come only from (hc_mult, dtype) — and from M % TILE_M
    divisibility, which cuTile specializes on. Every case here uses an odd
    token count on purpose: that compiles only the predicated (superset)
    binaries. The TILE_M-aligned variants are covered end-to-end by
    tests/ops/test_deepseek_v4_patches.py (M=256) and by the D=4096 S=8192
    kernel benchmark.
    """
    _run_case(2, 333, 512, 4, 20, torch.float32)  # odd S
    _run_case(1, 127, 256, 4, 5, torch.float32)  # reuses the H=4 binaries
    _run_case(2, 257, 256, 2, 5, torch.float32)  # smoke-config geometry, odd S
    _run_case(2, 65, 256, 2, 20, torch.float32)  # reuses the H=2 binaries
    print("✓ fused_hyper_connection matches upstream (fp32)")


def test_hyper_connection_bf16():
    """bf16 streams: params stay fp32 (as in the real model); outputs at bf16
    rounding level, fp32 outputs (post/comb) and param grads stay tight.

    hc_mult=2 bf16 is exercised end-to-end (patched tiny model, fwd+bwd grad
    comparison) by tests/ops/test_deepseek_v4_patches.py; skipping it here
    keeps the JIT budget inside the suite's runtime target."""
    _run_case(1, 511, 512, 4, 20, torch.bfloat16)
    print("✓ fused_hyper_connection matches upstream (bf16)")


def test_hc_combine_matches_upstream():
    """Residual combine vs the decoder layer's exact expression."""
    from bastile.ops.hyper_connection import fused_hc_combine

    for B, S, D, H, dtype in [
        (2, 333, 512, 4, torch.float32),  # odd S (see JIT-budget note above)
        (2, 257, 256, 2, torch.float32),
        (1, 511, 512, 4, torch.bfloat16),
    ]:
        torch.manual_seed(2000 + B + S + D + H)
        post = torch.randn(B, S, H, device="cuda").requires_grad_(True)
        comb = torch.rand(B, S, H, H, device="cuda").requires_grad_(True)
        sub = torch.randn(B, S, D, device="cuda", dtype=dtype).requires_grad_(True)
        hs = torch.randn(B, S, H, D, device="cuda", dtype=dtype).requires_grad_(True)
        p2, c2, s2, h2 = (t.detach().clone().requires_grad_(True) for t in (post, comb, sub, hs))

        # Upstream decoder-layer math (modeling_deepseek_v4.DeepseekV4DecoderLayer).
        out_ref = p2.to(dtype).unsqueeze(-1) * s2.unsqueeze(-2) + torch.matmul(c2.to(dtype).transpose(-1, -2), h2)
        out_fus = fused_hc_combine(post, comb, sub, hs)

        g = torch.randn_like(out_ref)
        (out_ref.float() * g.float()).sum().backward()
        (out_fus.float() * g.float()).sum().backward()

        rtol = FP32_RTOL if dtype == torch.float32 else BF16_RTOL
        worst = 0.0
        for name, a, b in [
            ("out", out_fus, out_ref),
            ("d_post", post.grad, p2.grad),
            ("d_comb", comb.grad, c2.grad),
            ("d_sub", sub.grad, s2.grad),
            ("d_streams", hs.grad, h2.grad),
        ]:
            worst = max(worst, _assert_rel(name, a, b, rtol))
        print(f"  ✓ combine B={B} S={S} D={D} H={H} {str(dtype).split('.')[-1]}: worst rel err {worst:.2e}")
    print("✓ fused_hc_combine matches upstream decoder-layer math")


def test_hyper_head_matches_upstream():
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4HyperHead

    from bastile.ops.hyper_connection import fused_hyper_head

    for B, S, D, H, dtype in [
        (1, 333, 512, 4, torch.float32),  # reuses the site binaries (no HEAD variants exist)
        (2, 257, 256, 2, torch.float32),
        (1, 511, 512, 4, torch.bfloat16),
    ]:
        torch.manual_seed(3000 + B + S + D + H)
        cfg = _HCConfig(D, H, 5)
        mod = DeepseekV4HyperHead(cfg).to("cuda")
        with torch.no_grad():
            mod.hc_fn.normal_(0, 0.02)
            mod.hc_base.normal_(0, 0.5)
            mod.hc_scale.fill_(1.05)

        x_ref = torch.randn(B, S, H, D, device="cuda", dtype=dtype).requires_grad_(True)
        x_fus = x_ref.detach().clone().requires_grad_(True)
        fn = mod.hc_fn.detach().clone().requires_grad_(True)
        base = mod.hc_base.detach().clone().requires_grad_(True)
        scale = mod.hc_scale.detach().clone().requires_grad_(True)

        out_ref = mod(x_ref)
        out_fus = fused_hyper_head(x_fus, fn, base, scale, H, cfg.rms_norm_eps, cfg.hc_eps)
        g = torch.randn_like(out_ref)
        (out_ref.float() * g.float()).sum().backward()
        (out_fus.float() * g.float()).sum().backward()

        rtol = FP32_RTOL if dtype == torch.float32 else BF16_RTOL
        worst = 0.0
        for name, a, b in [
            ("out", out_fus, out_ref),
            ("d_x", x_fus.grad, x_ref.grad),
            ("d_fn", fn.grad, mod.hc_fn.grad),
            ("d_base", base.grad, mod.hc_base.grad),
            ("d_scale", scale.grad, mod.hc_scale.grad),
        ]:
            worst = max(worst, _assert_rel(name, a, b, rtol))
        print(f"  ✓ head B={B} S={S} D={D} H={H} {str(dtype).split('.')[-1]}: worst rel err {worst:.2e}")
    print("✓ fused_hyper_head matches upstream")


def test_determinism():
    """Bit-identical outputs and grads across repeated runs (fixed-order
    reductions, no float atomics)."""
    from bastile.ops.hyper_connection import fused_hyper_connection

    torch.manual_seed(7)
    x = torch.randn(2, 511, 4, 512, device="cuda", dtype=torch.bfloat16)
    fn = torch.randn(24, 4 * 512, device="cuda") * 0.02
    base = torch.randn(24, device="cuda") * 0.3
    scale = torch.tensor([1.0, 0.9, 1.1], device="cuda")

    results = []
    for _ in range(2):
        xi = x.clone().requires_grad_(True)
        fni = fn.clone().requires_grad_(True)
        bi = base.clone().requires_grad_(True)
        si = scale.clone().requires_grad_(True)
        p, c, col = fused_hyper_connection(xi, fni, bi, si, 4, 20)
        (p.sum() + c.sum() + col.float().sum()).backward()
        results.append((p.detach(), c.detach(), col.detach(), xi.grad, fni.grad, bi.grad, si.grad))

    names = ["post", "comb", "collapsed", "d_x", "d_fn", "d_base", "d_scale"]
    for name, a, b in zip(names, results[0], results[1]):
        assert torch.equal(a, b), f"{name} not bit-identical across runs"
    print("✓ fused_hyper_connection is bit-identical across runs")


def run_all():
    print("=" * 60)
    print("Fused Hyper-Connection (DeepSeek-V4 mHC) Tests")
    print("=" * 60)
    test_hyper_connection_matches_upstream()
    test_hyper_connection_bf16()
    test_hc_combine_matches_upstream()
    test_hyper_head_matches_upstream()
    test_determinism()
    print("✓ All hyper-connection tests passed\n")


if __name__ == "__main__":
    run_all()
