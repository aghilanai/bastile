"""
End-to-end smoke test for the deepseek_v4 (DeepSeek-V4-Flash) bastile patches.

Builds a tiny random-init DeepseekV4ForCausalLM, runs one training fwd+bwd
unpatched vs bastile.apply(model_type="deepseek_v4") patched on identical
inputs/seeds, and checks loss + parameter grads agree within bf16 tolerance.
Also exercises the output_router_logits aux-loss path. Then resets and checks
unpatched behavior is restored exactly.

apply() includes the routed-experts fused path: the grouped_mm dispatcher
routes DeepseekV4Experts through the CuTile kernels with its clamped-SwiGLU
limit, so this test exercises the full patch set end to end.

The csa_attention patch is exercised for real (asserted via the fast-path hit
counter, exactly one hit per forward): the tiny geometry (S=128, H=4, D=64,
T_c=32, topk 8, window 32, bf16) is inside the kernel-validated envelope of
tests/ops/test_dsa_attention.py, so no shape fallback triggers. Layer 0
(sliding_attention) gets the patched class too but falls back to eager.
"""

import torch

SEED = 1234
BATCH_SIZE = 2
SEQ_LEN = 128
VOCAB = 8192


def _make_config():
    """Tiny DeepSeek-V4 config that still exercises every patched path.

    Knobs (why each is set):
    - num_hidden_layers=2 with mlp_layer_types=["hash_moe", "moe"]: one frozen
      hash-routed layer + one learned top-k layer, so both router types and
      the recorded router_logits (TopKRouter only) are covered.
    - layer_types=["sliding_attention", "compressed_sparse_attention"]: one
      plain sliding layer and one CSA layer so the compressor/indexer RMSNorms
      and both rope parameter sets ("main"/"compress") run.
    - head_dim=64 / partial_rotary_factor=0.25 -> qk_rope_head_dim=16 (even,
      interleaved-pair friendly), scaled down from Flash's 512/64.
    - o_groups=2, o_lora_rank=32: grouped output projection shapes must divide
      num_heads*head_dim (4*64/2 = 128 per group).
    - index_*: shrunk Lightning-Indexer (2 heads x 32 dims, topk 8) so the CSA
      layer trains fast; compress rate stays at the default 4 -> 32 compressed
      entries at SEQ_LEN=128.
    - hc_mult=2, hc_sinkhorn_iters=5: keep the mHC residual streams (the model
      always uses them) but cheap.
    - swiglu_limit=0.5: low enough that random-init preactivations actually
      clamp, so the clamped-SwiGLU patch path is genuinely exercised.
    - use_cache=False: pure training forward, no compressor cache state.
    - sliding_window=32 < SEQ_LEN so the window mask is non-trivial.
    """
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

    return DeepseekV4Config(
        vocab_size=VOCAB,
        hidden_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        q_lora_rank=64,
        partial_rotary_factor=0.25,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=1,
        layer_types=["sliding_attention", "compressed_sparse_attention"],
        mlp_layer_types=["hash_moe", "moe"],
        sliding_window=32,
        o_groups=2,
        o_lora_rank=32,
        index_n_heads=2,
        index_head_dim=32,
        index_topk=8,
        hc_mult=2,
        hc_sinkhorn_iters=5,
        swiglu_limit=0.5,
        max_position_embeddings=512,
        use_cache=False,
    )


def _build_model(config):
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4ForCausalLM

    torch.manual_seed(SEED)
    model = DeepseekV4ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16)
    model.train()
    return model


def _make_inputs(config):
    torch.manual_seed(SEED + 1)
    input_ids = torch.randint(0, config.vocab_size, (BATCH_SIZE, SEQ_LEN), device="cuda")
    labels = input_ids.clone()
    return input_ids, labels


def _fwd_bwd(model, input_ids, labels, **fwd_kwargs):
    for p in model.parameters():
        p.grad = None
    torch.manual_seed(SEED + 2)  # identical seeds for any stochastic ops
    outputs = model(input_ids=input_ids, labels=labels, **fwd_kwargs)
    outputs.loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    aux = outputs.aux_loss.detach().float() if outputs.aux_loss is not None else None
    return outputs.loss.detach().float(), grads, aux


def _compare_grads(grads_patched, grads_ref):
    assert grads_patched.keys() == grads_ref.keys(), "Parameter grad sets differ"
    worst_name, worst_err = None, -1.0
    for name in grads_ref:
        g_ref = grads_ref[name].float()
        g_pat = grads_patched[name].float()
        err = (g_pat - g_ref).abs().max().item()
        scale = g_ref.abs().max().item()
        if err / max(scale, 1e-6) > worst_err:
            worst_name, worst_err = name, err / max(scale, 1e-6)
        torch.testing.assert_close(
            g_pat,
            g_ref,
            rtol=5e-2,
            atol=max(2e-2, 5e-2 * scale),
            msg=lambda m, n=name: f"grad mismatch for {n}: {m}",
        )
    print(f"  worst relative grad err: {worst_err:.2e} ({worst_name})")


def test_patched_matches_unpatched():
    import bastile

    config = _make_config()
    input_ids, labels = _make_inputs(config)

    # Baseline: unpatched.
    model = _build_model(config)
    loss_ref, grads_ref, _ = _fwd_bwd(model, input_ids, labels)
    del model
    torch.cuda.empty_cache()

    # Patched: same seed -> identical weights.
    applied = bastile.apply(model_type="deepseek_v4")
    expected = {
        "rms_norm_deepseek_v4",
        "swiglu_deepseek_v4",
        "hyper_connection_deepseek_v4",
        "hyper_head_deepseek_v4",
        "hc_residual_combine_deepseek_v4",
        "csa_attention_deepseek_v4",
        "fused_linear_cross_entropy_deepseek_v4",
    }
    missing = expected - set(applied)
    assert not missing, f"Patches not applied: {missing} (applied: {applied})"

    from bastile.ops.dsa_attention import get_deepseek_v4_attention_patch_class

    csa_attn_cls = get_deepseek_v4_attention_patch_class()
    csa_attn_cls._csa_fast_path_hits = 0

    try:
        model = _build_model(config)
        norm_cls = type(model.model.norm).__name__
        assert norm_cls == "CuTileDeepseekV4RMSNorm", f"RMSNorm not patched: {norm_cls}"
        mlp_cls = type(model.model.layers[0].mlp.shared_experts).__name__
        assert mlp_cls == "CuTileClampedSwiGLUMLP", f"shared-expert MLP not patched: {mlp_cls}"
        assert model.model.layers[0].mlp.shared_experts.limit == config.swiglu_limit
        layer_cls = type(model.model.layers[0]).__name__
        assert layer_cls == "CuTileDeepseekV4DecoderLayer", f"decoder layer not patched: {layer_cls}"
        hc_cls = type(model.model.layers[0].attn_hc).__name__
        assert hc_cls == "CuTileDeepseekV4HyperConnection", f"hyper-connection not patched: {hc_cls}"
        head_cls = type(model.model.hc_head).__name__
        assert head_cls == "CuTileDeepseekV4HyperHead", f"hyper head not patched: {head_cls}"
        # Both layers get the patched attention class; layer 1 is the CSA layer
        # that must take the fused path, layer 0 (sliding) falls back to eager.
        attn_cls = type(model.model.layers[1].self_attn).__name__
        assert attn_cls == "CuTileDeepseekV4Attention", f"attention not patched: {attn_cls}"

        loss_patched, grads_patched, _ = _fwd_bwd(model, input_ids, labels)
        assert csa_attn_cls._csa_fast_path_hits == 1, (
            f"CSA fused fast path expected exactly 1 hit (one CSA layer, one forward), "
            f"got {csa_attn_cls._csa_fast_path_hits}"
        )
        del model
        torch.cuda.empty_cache()
    finally:
        bastile.reset()

    print(f"  loss unpatched={loss_ref.item():.6f} patched={loss_patched.item():.6f}")
    torch.testing.assert_close(loss_patched, loss_ref, rtol=1e-2, atol=2e-2)
    _compare_grads(grads_patched, grads_ref)

    # After reset the modeling module must be restored...
    from transformers.models.deepseek_v4 import modeling_deepseek_v4 as m

    assert m.DeepseekV4RMSNorm.__name__ == "DeepseekV4RMSNorm", "RMSNorm class not restored"
    assert m.DeepseekV4MLP.__name__ == "DeepseekV4MLP", "MLP class not restored"
    assert m.DeepseekV4HyperConnection.__name__ == "DeepseekV4HyperConnection", "HyperConnection class not restored"
    assert m.DeepseekV4HyperHead.__name__ == "DeepseekV4HyperHead", "HyperHead class not restored"
    assert m.DeepseekV4DecoderLayer.__name__ == "DeepseekV4DecoderLayer", "DecoderLayer class not restored"
    assert m.DeepseekV4Attention.__name__ == "DeepseekV4Attention", "Attention class not restored"
    assert "core" not in m.DeepseekV4ForCausalLM.forward.__module__, "LCE forward not restored"

    # ... and a fresh model must reproduce the unpatched run bit-exactly.
    model = _build_model(config)
    loss_reset, grads_reset, _ = _fwd_bwd(model, input_ids, labels)
    del model
    torch.cuda.empty_cache()

    assert torch.equal(loss_reset, loss_ref), (
        f"Reset did not restore unpatched behavior: loss {loss_reset.item()} vs {loss_ref.item()}"
    )
    for name in grads_ref:
        assert torch.equal(grads_reset[name], grads_ref[name]), f"grad for {name} differs after reset"

    print("✓ deepseek_v4 patched fwd+bwd matches unpatched, reset restores baseline")


def test_aux_loss_path():
    """output_router_logits=True: aux loss must be computed identically and
    added to the fused-LCE training loss with the same coefficient."""
    import bastile

    config = _make_config()
    input_ids, labels = _make_inputs(config)

    model = _build_model(config)
    loss_ref, grads_ref, aux_ref = _fwd_bwd(model, input_ids, labels, output_router_logits=True)
    del model
    torch.cuda.empty_cache()
    assert aux_ref is not None, "unpatched run produced no aux_loss"

    bastile.apply(model_type="deepseek_v4")
    try:
        model = _build_model(config)
        loss_patched, grads_patched, aux_patched = _fwd_bwd(model, input_ids, labels, output_router_logits=True)
        del model
        torch.cuda.empty_cache()
    finally:
        bastile.reset()

    assert aux_patched is not None, "patched run produced no aux_loss"
    print(
        f"  loss unpatched={loss_ref.item():.6f} patched={loss_patched.item():.6f} "
        f"aux unpatched={aux_ref.item():.6f} patched={aux_patched.item():.6f}"
    )
    torch.testing.assert_close(aux_patched, aux_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(loss_patched, loss_ref, rtol=1e-2, atol=2e-2)
    _compare_grads(grads_patched, grads_ref)
    print("✓ deepseek_v4 aux-loss (output_router_logits) path matches unpatched")


def run_all():
    print("=" * 60)
    print("DeepseekV4 Patch Smoke Test")
    print("=" * 60)
    test_patched_matches_unpatched()
    test_aux_loss_path()
    print("✓ All deepseek_v4 patch tests passed\n")


if __name__ == "__main__":
    run_all()
