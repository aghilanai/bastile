"""
End-to-end smoke test for the cohere2_moe (North-Mini) bastile patches.

Builds a tiny random-init Cohere2MoeForCausalLM, runs one fwd+bwd unpatched
vs bastile.apply(model_type="cohere2_moe") patched on identical inputs/seeds,
and checks loss + parameter grads agree within bf16 tolerance. Then resets
and checks unpatched behavior is restored.
"""

import torch

SEED = 1234
BATCH_SIZE = 2
SEQ_LEN = 128
VOCAB = 8192


def _make_config():
    from tests.benchmarks.e2e.north_mini_profile import make_north_mini_config

    config = make_north_mini_config(2)  # layer 0 dense, layer 1 MoE (first_k_dense_replace=1)
    config.vocab_size = VOCAB  # shrink vocab to keep the test fast
    return config


def _build_model(config):
    from transformers.models.cohere2_moe.modeling_cohere2_moe import Cohere2MoeForCausalLM

    torch.manual_seed(SEED)
    model = Cohere2MoeForCausalLM(config).to(device="cuda", dtype=torch.bfloat16)
    model.train()
    return model


def _make_inputs(config):
    torch.manual_seed(SEED + 1)
    input_ids = torch.randint(0, config.vocab_size, (BATCH_SIZE, SEQ_LEN), device="cuda")
    labels = input_ids.clone()
    return input_ids, labels


def _fwd_bwd(model, input_ids, labels):
    for p in model.parameters():
        p.grad = None
    torch.manual_seed(SEED + 2)  # identical seeds for any stochastic ops
    outputs = model(input_ids=input_ids, labels=labels)
    outputs.loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return outputs.loss.detach().float(), grads


def test_patched_matches_unpatched():
    import bastile

    config = _make_config()
    input_ids, labels = _make_inputs(config)

    # Baseline: unpatched.
    model = _build_model(config)
    loss_ref, grads_ref = _fwd_bwd(model, input_ids, labels)
    del model
    torch.cuda.empty_cache()

    # Patched: same seed -> identical weights.
    applied = bastile.apply(model_type="cohere2_moe")
    expected = {
        "rms_norm_cohere2_moe",
        "rope_cohere2_moe",
        "fused_linear_cross_entropy_cohere2_moe",
    }
    missing = expected - set(applied)
    assert not missing, f"Patches not applied: {missing} (applied: {applied})"

    try:
        model = _build_model(config)
        norm_cls = type(model.model.norm).__name__
        assert norm_cls == "CuTileCohere2MoeRMSNorm", f"RMSNorm not patched: {norm_cls}"

        loss_patched, grads_patched = _fwd_bwd(model, input_ids, labels)
        del model
        torch.cuda.empty_cache()
    finally:
        bastile.reset()

    print(f"  loss unpatched={loss_ref.item():.6f} patched={loss_patched.item():.6f}")
    torch.testing.assert_close(loss_patched, loss_ref, rtol=1e-2, atol=2e-2)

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

    # After reset the fresh model must reproduce the unpatched loss exactly.
    from transformers.models.cohere2_moe import modeling_cohere2_moe as m

    assert m.Cohere2MoeRMSNorm.__name__ == "Cohere2MoeRMSNorm", "RMSNorm class not restored"
    assert m.apply_rotary_pos_emb.__module__ == m.__name__, "apply_rotary_pos_emb not restored"

    model = _build_model(config)
    loss_reset, grads_reset = _fwd_bwd(model, input_ids, labels)
    del model
    torch.cuda.empty_cache()

    assert torch.equal(loss_reset, loss_ref), (
        f"Reset did not restore unpatched behavior: loss {loss_reset.item()} vs {loss_ref.item()}"
    )
    for name in grads_ref:
        assert torch.equal(grads_reset[name], grads_ref[name]), f"grad for {name} differs after reset"

    print("✓ cohere2_moe patched fwd+bwd matches unpatched, reset restores baseline")


def test_gradient_checkpointing_composes():
    """HF gradient checkpointing must compose with the full bastile patch set.

    Uses an 8-layer North-Mini model with MoE recompute FORCED on, so the HF
    layer-level recompute nests around the MoE experts' own activation
    recompute: forward under no_grad, checkpoint replay in backward, then the
    experts backward re-runs its forward GEMMs again. Loss must be finite and
    gradients must flow to embeddings, expert weights, and lm_head.
    """
    import bastile
    from tests.benchmarks.e2e.north_mini_profile import make_north_mini_config

    config = make_north_mini_config(8)
    config.vocab_size = VOCAB
    config._attn_implementation = "sdpa"

    bastile.apply(model_type="cohere2_moe", moe_recompute=True)
    try:
        from transformers.models.cohere2_moe.modeling_cohere2_moe import Cohere2MoeForCausalLM

        torch.manual_seed(SEED)
        with torch.device("cuda"):
            model = Cohere2MoeForCausalLM(config)
        model = model.to(torch.bfloat16)
        model.train()
        model.gradient_checkpointing_enable()
        assert model.model.gradient_checkpointing, "gradient checkpointing did not enable"

        torch.manual_seed(SEED + 1)
        input_ids = torch.randint(0, config.vocab_size, (1, 1024), device="cuda")
        loss, grads = _fwd_bwd(model, input_ids, input_ids.clone())

        assert torch.isfinite(loss), f"loss not finite under grad ckpt: {loss.item()}"
        for name in (
            "model.embed_tokens.weight",
            "model.layers.4.mlp.experts.gate_up_proj",
            "model.layers.4.mlp.experts.down_proj",
            "lm_head.weight",
        ):
            g = grads.get(name)
            assert g is not None, f"no grad flowed to {name} under grad ckpt"
            assert torch.isfinite(g).all(), f"non-finite grad for {name} under grad ckpt"
            assert g.abs().sum() > 0, f"all-zero grad for {name} under grad ckpt"
        print(
            f"  8L patched model + gradient_checkpointing_enable() + moe_recompute=True: "
            f"loss={loss.item():.4f}, grads finite and nonzero ({len(grads)} params)"
        )

        del model, grads
        torch.cuda.empty_cache()
    finally:
        bastile.reset()

    print("✓ HF gradient checkpointing composes with bastile patches (incl. MoE recompute)")


def run_all():
    print("=" * 60)
    print("Cohere2Moe Patch Smoke Test")
    print("=" * 60)
    test_patched_matches_unpatched()
    test_gradient_checkpointing_composes()
    print("✓ All cohere2_moe patch tests passed\n")


if __name__ == "__main__":
    run_all()
