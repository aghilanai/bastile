"""
Unit tests for the interleaved (Cohere-style) CuTile RoPE kernel.

Compares forward and backward against the upstream cohere2_moe
apply_rotary_pos_emb, with cos/sin produced by Cohere2MoeRotaryEmbedding
exactly as during training.
"""

import torch


def _north_mini_rotary():
    from transformers.models.cohere2_moe.modeling_cohere2_moe import Cohere2MoeRotaryEmbedding

    from tests.benchmarks.e2e.north_mini_profile import make_north_mini_config

    config = make_north_mini_config(2)
    return Cohere2MoeRotaryEmbedding(config).to("cuda")


def _make_inputs(rotary, batch_size, seq_len, head_dim, dtype, n_q_heads=32, n_kv_heads=4):
    x = torch.randn(batch_size, seq_len, 2048, device="cuda", dtype=dtype)
    position_ids = torch.arange(seq_len, device="cuda").unsqueeze(0).expand(batch_size, -1)
    cos, sin = rotary(x, position_ids)
    q = torch.randn(batch_size, n_q_heads, seq_len, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(batch_size, n_kv_heads, seq_len, head_dim, device="cuda", dtype=dtype)
    return q, k, cos, sin


def test_forward_matches_upstream():
    """Forward should match upstream (bit-exact bf16, ~1e-6 fp32)."""
    from transformers.models.cohere2_moe.modeling_cohere2_moe import apply_rotary_pos_emb as ref_rope

    from bastile.ops.rope_interleaved import apply_rotary_pos_emb as ct_rope

    torch.manual_seed(0)
    rotary = _north_mini_rotary()

    for dtype in (torch.bfloat16, torch.float32):
        for batch_size, seq_len in ((1, 64), (2, 1023), (1, 4096)):
            q, k, cos, sin = _make_inputs(rotary, batch_size, seq_len, 128, dtype)

            q_ref, k_ref = ref_rope(q, k, cos, sin)
            q_ct, k_ct = ct_rope(q, k, cos, sin)

            assert q_ct.shape == q_ref.shape and q_ct.dtype == q_ref.dtype
            assert k_ct.shape == k_ref.shape and k_ct.dtype == k_ref.dtype

            if dtype == torch.bfloat16:
                assert torch.equal(q_ct, q_ref), f"q not bit-exact (B={batch_size}, T={seq_len})"
                assert torch.equal(k_ct, k_ref), f"k not bit-exact (B={batch_size}, T={seq_len})"
            else:
                torch.testing.assert_close(q_ct, q_ref, rtol=1e-5, atol=2e-6)
                torch.testing.assert_close(k_ct, k_ref, rtol=1e-5, atol=2e-6)
    print("✓ Interleaved RoPE forward matches upstream (bf16 bit-exact)")


def test_backward_matches_upstream_autograd():
    """Backward grads should match autograd through the upstream implementation."""
    from transformers.models.cohere2_moe.modeling_cohere2_moe import apply_rotary_pos_emb as ref_rope

    from bastile.ops.rope_interleaved import apply_rotary_pos_emb as ct_rope

    torch.manual_seed(1)
    rotary = _north_mini_rotary()

    for dtype in (torch.bfloat16, torch.float32):
        for batch_size, seq_len in ((1, 64), (2, 1023)):
            q, k, cos, sin = _make_inputs(rotary, batch_size, seq_len, 128, dtype)
            q = q.requires_grad_(True)
            k = k.requires_grad_(True)

            q_ref, k_ref = ref_rope(q, k, cos, sin)
            dq_out = torch.randn_like(q_ref)
            dk_out = torch.randn_like(k_ref)
            gq_ref, gk_ref = torch.autograd.grad((q_ref, k_ref), (q, k), (dq_out, dk_out))

            q2 = q.detach().clone().requires_grad_(True)
            k2 = k.detach().clone().requires_grad_(True)
            q_ct, k_ct = ct_rope(q2, k2, cos, sin)
            gq_ct, gk_ct = torch.autograd.grad((q_ct, k_ct), (q2, k2), (dq_out, dk_out))

            if dtype == torch.bfloat16:
                assert torch.equal(gq_ct, gq_ref), f"dq not bit-exact (B={batch_size}, T={seq_len})"
                assert torch.equal(gk_ct, gk_ref), f"dk not bit-exact (B={batch_size}, T={seq_len})"
            else:
                torch.testing.assert_close(gq_ct, gq_ref, rtol=1e-5, atol=2e-6)
                torch.testing.assert_close(gk_ct, gk_ref, rtol=1e-5, atol=2e-6)
    print("✓ Interleaved RoPE backward matches upstream autograd")


def test_transposed_view_input():
    """Should accept the non-contiguous (transposed) views the model produces."""
    from transformers.models.cohere2_moe.modeling_cohere2_moe import apply_rotary_pos_emb as ref_rope

    from bastile.ops.rope_interleaved import apply_rotary_pos_emb as ct_rope

    torch.manual_seed(2)
    rotary = _north_mini_rotary()
    batch_size, seq_len, head_dim = 2, 129, 128

    x = torch.randn(batch_size, seq_len, 2048, device="cuda", dtype=torch.bfloat16)
    position_ids = torch.arange(seq_len, device="cuda").unsqueeze(0).expand(batch_size, -1)
    cos, sin = rotary(x, position_ids)

    # (B, T, H, D).transpose(1, 2) like Cohere2MoeAttention does.
    q = torch.randn(batch_size, seq_len, 32, head_dim, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(batch_size, seq_len, 4, head_dim, device="cuda", dtype=torch.bfloat16).transpose(1, 2)

    q_ref, k_ref = ref_rope(q, k, cos, sin)
    q_ct, k_ct = ct_rope(q, k, cos, sin)

    assert torch.equal(q_ct, q_ref)
    assert torch.equal(k_ct, k_ref)
    print("✓ Interleaved RoPE handles transposed (non-contiguous) inputs")


def run_all():
    print("=" * 60)
    print("Interleaved RoPE (cohere2_moe) Tests")
    print("=" * 60)
    test_forward_matches_upstream()
    test_backward_matches_upstream_autograd()
    test_transposed_view_input()
    print("✓ All interleaved RoPE tests passed\n")


if __name__ == "__main__":
    run_all()
