"""
Core patching functionality for Bastile.

Handles applying and resetting CuTile kernel patches to PyTorch and HuggingFace.
"""

import importlib
import logging
from typing import Any

import torch
from torch import nn

from .registry import PatchInfo, clone_patch, get_registry, register_patch

logger = logging.getLogger(__name__)

# Original ForCausalLM.forward implementations replaced by the fused
# linear-cross-entropy patch, keyed by patch name, so reset() can restore them.
_lce_originals: dict[str, tuple[str, str, Any]] = {}

# Original grouped_mm experts forward, stored while the bastile dispatcher is installed.
_experts_originals: dict[str, Any] = {}


_INCOMPATIBLE = object()  # sentinel: module cannot use the fused path


def _moe_experts_gate_limit(module: Any):
    """Clamp limit for the module's gating: None (plain SwiGLU), a float
    (DeepSeek-V4-style clamped SwiGLU), or _INCOMPATIBLE for custom gates the
    fused kernels don't implement."""
    try:
        from transformers.integrations.moe import _default_apply_gate
    except ImportError:
        return _INCOMPATIBLE
    apply_gate = type(module)._apply_gate
    if apply_gate is _default_apply_gate:
        return None
    try:
        from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts

        limit = getattr(module, "limit", None)
        if apply_gate is DeepseekV4Experts._apply_gate and limit is not None and limit > 0:
            return float(limit)
    except ImportError:
        pass
    return _INCOMPATIBLE


def _moe_experts_module_compatible(module: Any) -> bool:
    """True when the experts module matches the fused kernels' contract.

    The CuTile path implements the cohere2_moe/deepseek_v4 geometry:
    concatenated non-transposed [gate;up] weights, no biases, SwiGLU gating
    (plain or DeepSeek-V4 clamped). Anything else falls back to the stock
    grouped_mm path.
    """
    return (
        getattr(module, "has_gate", False)
        and not getattr(module, "has_bias", True)
        and not getattr(module, "is_transposed", True)
        and getattr(module, "is_concatenated", False)
        and _moe_experts_gate_limit(module) is not _INCOMPATIBLE
        and getattr(getattr(module, "config", None), "hidden_act", None) == "silu"
        and getattr(module, "gate_up_proj", None) is not None
        and module.gate_up_proj.dtype == torch.bfloat16
        and module.gate_up_proj.is_cuda
    )


def _bastile_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """grouped_mm dispatch override: fused CuTile path when compatible."""
    if _moe_experts_module_compatible(self):
        from .ops.moe import moe_experts

        return moe_experts(
            hidden_states,
            top_k_index,
            top_k_weights,
            self.gate_up_proj,
            self.down_proj,
            self.num_experts,
            swiglu_limit=_moe_experts_gate_limit(self),
        )
    original = _experts_originals.get("moe_experts_grouped_mm")
    if original is None:  # not installed (direct call) — use the live upstream fn
        from transformers.integrations.moe import grouped_mm_experts_forward as original
    return original(self, hidden_states, top_k_index, top_k_weights)


def _apply_moe_experts_hook() -> list[str]:
    """Route the 'grouped_mm' experts implementation through the CuTile fused path.

    transformers dispatches experts through ALL_EXPERTS_FUNCTIONS (default key
    'grouped_mm'), not through a module attribute, so this hook mutates the
    interface's global mapping rather than going through the patch registry.
    Also registers an explicit 'bastile' key so users can opt in via
    `experts_implementation="bastile"` in from_pretrained.
    """
    try:
        from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
    except ImportError as e:
        logger.warning(f"Could not apply MoE experts hook: {e}")
        return []

    applied = []
    ALL_EXPERTS_FUNCTIONS.register("bastile", _bastile_experts_forward)
    applied.append("moe_experts_bastile")
    if "moe_experts_grouped_mm" not in _experts_originals:
        _experts_originals["moe_experts_grouped_mm"] = ALL_EXPERTS_FUNCTIONS._global_mapping["grouped_mm"]
        ALL_EXPERTS_FUNCTIONS.register("grouped_mm", _bastile_experts_forward)
        logger.info("Applied MoE experts hook: grouped_mm now dispatches to CuTile fused path when compatible")
    applied.append("moe_experts_grouped_mm")
    return applied


def _ensure_qwen3_5_compat_patches_registered() -> None:
    """Register Qwen3.5 aliases for the existing CuTile kernels."""
    registry = get_registry()

    if registry.get("rope_qwen3_5") is None:
        clone_patch(
            "rope_qwen3",
            name="rope_qwen3_5",
            description="CuTile RoPE for Qwen3.5 models",
            target_module="transformers.models.qwen3_5.modeling_qwen3_5",
            target_attr="apply_rotary_pos_emb",
            models=["qwen3_5"],
        )

    if registry.get("swiglu_qwen3_5") is None:
        clone_patch(
            "swiglu_qwen3",
            name="swiglu_qwen3_5",
            description="CuTile SwiGLU MLP with fast math for Qwen3.5",
            target_module="transformers.models.qwen3_5.modeling_qwen3_5",
            target_attr="Qwen3_5MLP",
            models=["qwen3_5"],
        )

    if registry.get("rms_norm_qwen3_5") is None:
        from .ops.rms_norm import rms_norm

        class CuTileQwen3_5RMSNorm(nn.Module):
            """Qwen3.5 RMSNorm wrapper backed by the existing CuTile kernel."""

            def __init__(self, dim: int, eps: float = 1e-6):
                super().__init__()
                self.eps = eps
                self.weight = nn.Parameter(torch.zeros(dim))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return rms_norm(x, 1.0 + self.weight, self.eps)

            def extra_repr(self) -> str:
                return f"{tuple(self.weight.shape)}, eps={self.eps}"

        register_patch(
            name="rms_norm_qwen3_5",
            description="CuTile RMSNorm for Qwen3.5 (preserves 1 + weight semantics)",
            target_module="transformers.models.qwen3_5.modeling_qwen3_5",
            target_attr="Qwen3_5RMSNorm",
            replacement=CuTileQwen3_5RMSNorm,
            has_backward=True,
            priority=10,
            models=["qwen3_5"],
        )


def _ensure_cohere2_moe_patches_registered() -> None:
    """Register cohere2_moe (North-Mini) patches for the CuTile kernels."""
    registry = get_registry()

    if registry.get("rms_norm_cohere2_moe") is None:
        from .ops.rms_norm import rms_norm

        class CuTileCohere2MoeRMSNorm(nn.Module):
            """Cohere2Moe RMSNorm wrapper backed by the CuTile kernel.

            Cohere scales by weight AFTER downcasting the normed activations
            to the input dtype (``weight * hidden.to(input_dtype)``), hence
            ``downcast_before_scale=True`` for bit-exact bf16 parity.
            """

            def __init__(self, hidden_size, eps: float = 1e-6):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(hidden_size))
                self.variance_epsilon = eps

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return rms_norm(x, self.weight, self.variance_epsilon, downcast_before_scale=True)

            def extra_repr(self) -> str:
                return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"

        register_patch(
            name="rms_norm_cohere2_moe",
            description="CuTile RMSNorm for Cohere2Moe (weight applied after downcast)",
            target_module="transformers.models.cohere2_moe.modeling_cohere2_moe",
            target_attr="Cohere2MoeRMSNorm",
            replacement=CuTileCohere2MoeRMSNorm,
            has_backward=True,
            priority=10,
            models=["cohere2_moe"],
        )

    if registry.get("rope_cohere2_moe") is None:
        from .ops.rope_interleaved import apply_rotary_pos_emb as rope_interleaved_apply

        register_patch(
            name="rope_cohere2_moe",
            description="CuTile RoPE for Cohere2Moe (interleaved rotary layout)",
            target_module="transformers.models.cohere2_moe.modeling_cohere2_moe",
            target_attr="apply_rotary_pos_emb",
            replacement=rope_interleaved_apply,
            has_backward=True,
            priority=10,
            models=["cohere2_moe"],
        )

    if registry.get("swiglu_cohere2_moe") is None:
        # Only layer 0 (and shared experts, absent in North-Mini) uses the dense
        # Cohere2MoeMLP, but the patch is free: same ctor signature as Qwen3MLP.
        clone_patch(
            "swiglu_qwen3",
            name="swiglu_cohere2_moe",
            description="CuTile SwiGLU MLP with fast math for Cohere2Moe dense layers",
            target_module="transformers.models.cohere2_moe.modeling_cohere2_moe",
            target_attr="Cohere2MoeMLP",
            models=["cohere2_moe"],
        )

    # MoE experts patch registered in ops/moe (see experts.py)


def _ensure_deepseek_v4_patches_registered() -> None:
    """Register deepseek_v4 (DeepSeek-V4-Flash) patches for the CuTile kernels."""
    registry = get_registry()

    if registry.get("rms_norm_deepseek_v4") is None:
        from .ops.rms_norm import rms_norm

        class CuTileDeepseekV4RMSNorm(nn.Module):
            """DeepseekV4 RMSNorm wrapper backed by the CuTile kernel.

            DeepseekV4RMSNorm scales by weight AFTER downcasting the normed
            activations to the input dtype (``weight * hidden.to(input_dtype)``,
            T5/Cohere order), hence ``downcast_before_scale=True`` for bit-exact
            bf16 parity.
            """

            def __init__(self, hidden_size, eps: float = 1e-6):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(hidden_size))
                self.variance_epsilon = eps

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return rms_norm(x, self.weight, self.variance_epsilon, downcast_before_scale=True)

            def extra_repr(self) -> str:
                return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"

        register_patch(
            name="rms_norm_deepseek_v4",
            description="CuTile RMSNorm for DeepseekV4 (weight applied after downcast)",
            target_module="transformers.models.deepseek_v4.modeling_deepseek_v4",
            target_attr="DeepseekV4RMSNorm",
            replacement=CuTileDeepseekV4RMSNorm,
            has_backward=True,
            priority=10,
            models=["deepseek_v4"],
        )

    if registry.get("swiglu_deepseek_v4") is None:
        from .ops.swiglu import CuTileClampedSwiGLUMLP

        # DeepseekV4MLP is the shared expert on EVERY layer and runs dense
        # per-token, so this clamped SwiGLU carries real traffic (unlike the
        # cohere2_moe dense-layer patch).
        register_patch(
            name="swiglu_deepseek_v4",
            description="CuTile clamped SwiGLU MLP for DeepseekV4 shared experts (swiglu_limit clamp)",
            target_module="transformers.models.deepseek_v4.modeling_deepseek_v4",
            target_attr="DeepseekV4MLP",
            replacement=CuTileClampedSwiGLUMLP,
            has_backward=True,
            priority=10,
            models=["deepseek_v4"],
        )

    # Fused mHC hyper-connection patches (ops/hyper_connection.py): a mix +
    # collapse CuTile kernel pair per HC site (flat-H*D RMSNorm folded into
    # the mix dots + sigmoid/softmax/Sinkhorn in registers, then the
    # pre-weighted collapse), the HyperHead collapse, and the decoder layer's
    # residual combine.
    if registry.get("hyper_connection_deepseek_v4") is None:
        try:
            from .ops.hyper_connection import get_deepseek_v4_patch_classes

            hc_cls, hc_head_cls, hc_layer_cls = get_deepseek_v4_patch_classes()
        except ImportError:
            logger.debug("transformers deepseek_v4 unavailable; skipping mHC hyper-connection patches")
        else:
            register_patch(
                name="hyper_connection_deepseek_v4",
                description="Fused CuTile mHC hyper-connection for DeepseekV4 (flat RMSNorm + mix dots + Sinkhorn + collapse)",
                target_module="transformers.models.deepseek_v4.modeling_deepseek_v4",
                target_attr="DeepseekV4HyperConnection",
                replacement=hc_cls,
                has_backward=True,
                priority=10,
                models=["deepseek_v4"],
            )
            register_patch(
                name="hyper_head_deepseek_v4",
                description="Fused CuTile HyperHead final stream collapse for DeepseekV4",
                target_module="transformers.models.deepseek_v4.modeling_deepseek_v4",
                target_attr="DeepseekV4HyperHead",
                replacement=hc_head_cls,
                has_backward=True,
                priority=10,
                models=["deepseek_v4"],
            )
            register_patch(
                name="hc_residual_combine_deepseek_v4",
                description="Fused CuTile mHC residual combine in the DeepseekV4 decoder layer (post*sub + comb^T @ streams in one pass)",
                target_module="transformers.models.deepseek_v4.modeling_deepseek_v4",
                target_attr="DeepseekV4DecoderLayer",
                replacement=hc_layer_cls,
                has_backward=True,
                priority=10,
                models=["deepseek_v4"],
            )

    # Fused compressed-sparse attention (ops/dsa_attention.py): swaps the eager
    # materialized-logits attention core of compressed_sparse_attention layers
    # for the csa_attention autograd op (window + gathered-topk + sink online
    # softmax, deterministic backward). Sliding/HCA layers and unsupported
    # calls (cache, dropout, padding masks, non-bf16, odd geometry) keep the
    # upstream eager path via in-forward fallback.
    if registry.get("csa_attention_deepseek_v4") is None:
        try:
            from .ops.dsa_attention import get_deepseek_v4_attention_patch_class

            csa_attn_cls = get_deepseek_v4_attention_patch_class()
        except ImportError:
            logger.debug("transformers deepseek_v4 unavailable; skipping CSA attention patch")
        else:
            register_patch(
                name="csa_attention_deepseek_v4",
                description="Fused CuTile compressed-sparse attention for DeepseekV4 CSA layers",
                target_module="transformers.models.deepseek_v4.modeling_deepseek_v4",
                target_attr="DeepseekV4Attention",
                replacement=csa_attn_cls,
                has_backward=True,
                priority=10,
                models=["deepseek_v4"],
            )

    # RoPE deliberately NOT patched for deepseek_v4. V4's apply_rotary_pos_emb
    # is a single-tensor partial rotary: it rotates only the trailing
    # qk_rope_head_dim (64) of head_dim (512) channels, takes HALF-sized
    # cos/sin (one entry per interleaved pair, expanded via
    # repeat_interleave(2)), and is also invoked for the inverse rotation of
    # the attention output and inside the CSA/HCA compressors/indexer. The
    # existing CuTile kernels (ops/rope.py split-half, ops/rope_interleaved.py
    # q/k-pair full-dim with pairwise-duplicated cos/sin) match neither the
    # signature nor the layout, so this needs a new kernel — and with only
    # 12.5% of head channels rotated the eager cost is dominated by the
    # torch.cat nope/rope reassembly, a small slice of end-to-end time. Not
    # worth a bespoke kernel now.

    # MoE experts patch: DeepseekV4Experts overrides _apply_gate (clamped
    # SwiGLU), which the current _moe_experts_module_compatible() gate rejects
    # by design; the fused experts path is extended separately in ops/moe.


def _bastile_lce_forward_deepseek_v4(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    labels=None,
    use_cache=None,
    output_router_logits=None,
    logits_to_keep=0,
    **kwargs,
):
    """DeepseekV4ForCausalLM.forward with fused linear cross-entropy.

    Mirrors the upstream forward exactly (MoeCausalLMOutputWithPast with
    aux_loss/router_logits); the fused kernel only replaces the main CE in
    training — the aux load-balancing loss is computed identically and added
    with the same coefficient when output_router_logits is requested.
    """
    from .ops.fused_linear_cross_entropy import fused_linear_cross_entropy

    output_router_logits = (
        output_router_logits if output_router_logits is not None else self.config.output_router_logits
    )

    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_router_logits=output_router_logits,
        **kwargs,
    )

    hidden_states = outputs.last_hidden_state
    logits = None
    loss = None

    if self.training and labels is not None:
        # No logit scale in V4: logits = lm_head(hidden). Shift here (the
        # upstream loss_function shifts internally; the fused kernel does not).
        shift_hidden = hidden_states[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = fused_linear_cross_entropy(
            shift_hidden,
            self.lm_head.weight,
            shift_labels,
            bias=getattr(self.lm_head, "bias", None),
            ignore_index=-100,
        )
    else:
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        if labels is not None:
            loss = self.loss_function(logits, labels, self.vocab_size, **kwargs)

    aux_loss = None
    if output_router_logits:
        from transformers.models.deepseek_v4.modeling_deepseek_v4 import load_balancing_loss_func

        aux_loss = load_balancing_loss_func(
            outputs.router_logits,
            self.num_experts,
            self.num_experts_per_tok,
            attention_mask,
        )
        if labels is not None:
            loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)

    from transformers.modeling_outputs import MoeCausalLMOutputWithPast

    return MoeCausalLMOutputWithPast(
        loss=loss,
        aux_loss=aux_loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        router_logits=outputs.router_logits,
    )


def _bastile_lce_forward_cohere2_moe(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    labels=None,
    use_cache=None,
    logits_to_keep=0,
    **kwargs,
):
    from .ops.fused_linear_cross_entropy import fused_linear_cross_entropy

    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        **kwargs,
    )

    hidden_states = outputs.last_hidden_state
    logits = None
    loss = None

    if self.training and labels is not None:
        shift_hidden = hidden_states[..., :-1, :]
        # logits = (lm_head(h)) * logit_scale; CE(s * (h @ W^T)) == CE((s * h) @ W^T),
        # so fold logit_scale into the hidden states fed to the fused kernel.
        if self.logit_scale != 1.0:
            shift_hidden = shift_hidden * self.logit_scale
        shift_hidden = shift_hidden.contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = fused_linear_cross_entropy(
            shift_hidden,
            self.lm_head.weight,
            shift_labels,
            bias=getattr(self.lm_head, "bias", None),
            ignore_index=-100,
        )
    else:
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        logits = logits * self.logit_scale
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

    from transformers.modeling_outputs import MoeCausalLMOutputWithPast

    return MoeCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        router_logits=outputs.router_logits,
    )


def _bastile_lce_forward_qwen3_5(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    labels=None,
    use_cache=None,
    logits_to_keep=0,
    **kwargs,
):
    from .ops.fused_linear_cross_entropy import fused_linear_cross_entropy

    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        **kwargs,
    )

    hidden_states = outputs.last_hidden_state
    logits = None
    loss = None

    if self.training and labels is not None:
        shift_hidden = hidden_states[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = fused_linear_cross_entropy(
            shift_hidden,
            self.lm_head.weight,
            shift_labels,
            bias=getattr(self.lm_head, "bias", None),
            ignore_index=-100,
        )
    else:
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

    from transformers.modeling_outputs import CausalLMOutputWithPast

    return CausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
    )


def _import_module(module_path: str):
    """Dynamically import a module."""
    try:
        return importlib.import_module(module_path)
    except ImportError as e:
        logger.warning(f"Could not import {module_path}: {e}")
        return None


def _apply_patch(patch: PatchInfo) -> bool:
    """Apply a single patch. Returns True if successful."""
    if patch.is_applied:
        logger.debug(f"Patch '{patch.name}' already applied")
        return True

    module = _import_module(patch.target_module)
    if module is None:
        logger.warning(f"Could not apply patch '{patch.name}': module not found")
        return False

    if not hasattr(module, patch.target_attr):
        logger.warning(f"Could not apply patch '{patch.name}': {patch.target_attr} not found in {patch.target_module}")
        return False

    # Store original
    original = getattr(module, patch.target_attr)

    # Apply patch
    setattr(module, patch.target_attr, patch.replacement)

    # Mark as applied
    registry = get_registry()
    registry.mark_applied(patch.name, original)

    logger.info(f"Applied patch: {patch.name} ({patch.description})")
    return True


def _reset_patch(patch: PatchInfo) -> bool:
    """Reset a single patch. Returns True if successful."""
    if not patch.is_applied:
        logger.debug(f"Patch '{patch.name}' not applied, skipping reset")
        return True

    if patch.original is None:
        logger.warning(f"Cannot reset patch '{patch.name}': original not stored")
        return False

    module = _import_module(patch.target_module)
    if module is None:
        return False

    # Restore original
    setattr(module, patch.target_attr, patch.original)

    # Mark as reset
    registry = get_registry()
    registry.mark_reset(patch.name)

    logger.info(f"Reset patch: {patch.name}")
    return True


def apply(
    rms_norm: bool = True,
    swiglu: bool = True,
    rope: bool = True,
    csa_attention: bool = True,
    fused_linear_cross_entropy: bool = True,
    moe_experts: bool = True,
    model_type: str | None = None,
    **kwargs,
) -> list[str]:
    """
    Apply CuTile kernel patches to PyTorch/HuggingFace.

    Args:
        rms_norm: Whether to patch RMSNorm (default: True)
        swiglu: Whether to patch SwiGLU/MLP (default: True)
        rope: Whether to patch RoPE (default: True)
        csa_attention: Whether to patch DeepseekV4 compressed-sparse attention
            with the fused CuTile csa_attention op (default: True)
        fused_linear_cross_entropy: Whether to use fused linear + CE (default: True)
        moe_experts: Whether to route MoE expert dispatch through CuTile (default: True)
        model_type: Optional model type filter (e.g., 'qwen3')

    Returns:
        List of applied patch names

    Example:
        >>> import bastile
        >>> bastile.apply()
    """
    from . import ops  # noqa: F401

    _ensure_qwen3_5_compat_patches_registered()
    _ensure_cohere2_moe_patches_registered()
    _ensure_deepseek_v4_patches_registered()

    registry = get_registry()

    patch_filter = {
        "rms_norm": rms_norm,
        "swiglu": swiglu,
        "rope": rope,
        "csa_attention": csa_attention,
    }

    applied = []

    # Get all patches, optionally filtered by model type
    if model_type:
        patches = registry.get_for_model(model_type)
    else:
        patches = [registry.get(name) for name in registry.list_all()]
        patches = [p for p in patches if p is not None]

    for patch in patches:
        # Find matching filter
        should_apply = True
        for key, enabled in patch_filter.items():
            if key in patch.name or patch.name.startswith(key.split("_")[0]):
                should_apply = enabled
                break

        if should_apply and _apply_patch(patch):
            applied.append(patch.name)

    # Apply fused linear cross-entropy if requested
    # This patches Qwen3/Qwen3.5 ForCausalLM.forward to skip logits materialization
    if fused_linear_cross_entropy:
        from .ops.fused_linear_cross_entropy import bastile_lce_forward

        lce_targets = [
            ("qwen3", "transformers.models.qwen3.modeling_qwen3", "Qwen3ForCausalLM", bastile_lce_forward),
            (
                "qwen3_5",
                "transformers.models.qwen3_5.modeling_qwen3_5",
                "Qwen3_5ForCausalLM",
                _bastile_lce_forward_qwen3_5,
            ),
            (
                "gemma3_text",
                "transformers.models.gemma3.modeling_gemma3",
                "Gemma3ForCausalLM",
                bastile_lce_forward,
            ),
            (
                "cohere2_moe",
                "transformers.models.cohere2_moe.modeling_cohere2_moe",
                "Cohere2MoeForCausalLM",
                _bastile_lce_forward_cohere2_moe,
            ),
            (
                "deepseek_v4",
                "transformers.models.deepseek_v4.modeling_deepseek_v4",
                "DeepseekV4ForCausalLM",
                _bastile_lce_forward_deepseek_v4,
            ),
        ]

        for target_model_type, module_path, class_name, replacement in lce_targets:
            if model_type and model_type != target_model_type:
                continue
            try:
                module = importlib.import_module(module_path)
                cls = getattr(module, class_name)
                lce_name = f"fused_linear_cross_entropy_{target_model_type}"
                if lce_name not in _lce_originals:
                    _lce_originals[lce_name] = (module_path, class_name, cls.forward)
                cls.forward = replacement
                applied.append(lce_name)
                logger.info(
                    "Applied fused linear cross-entropy for %s (skips logits materialization)",
                    target_model_type,
                )
            except Exception as e:
                logger.warning(f"Could not apply fused linear cross-entropy for {target_model_type}: {e}")

    # Route MoE expert dispatch through the fused CuTile kernels
    if moe_experts and (model_type is None or model_type == "cohere2_moe"):
        applied += _apply_moe_experts_hook()

    # Warmup kernels to avoid JIT overhead during training
    try:
        from .autotune import warmup_all_kernels

        warmup_all_kernels()
    except Exception as e:
        logger.debug(f"Warmup skipped: {e}")

    return applied


def apply_to_model(model: Any, **kwargs) -> list[str]:
    """
    Apply patches relevant to a specific HuggingFace model.

    Args:
        model: A HuggingFace PreTrainedModel instance
        **kwargs: Same as apply()

    Returns:
        List of applied patch names
    """
    # Try to detect model type
    model_type = None
    if hasattr(model, "config") and hasattr(model.config, "model_type"):
        model_type = model.config.model_type

    logger.info(f"Applying patches for model type: {model_type}")
    return apply(model_type=model_type, **kwargs)


def reset(names: list[str] | None = None) -> list[str]:
    """
    Reset patches to original implementations.

    Args:
        names: Optional list of patch names to reset. If None, reset all.

    Returns:
        List of reset patch names
    """
    registry = get_registry()

    if names is None:
        names = registry.get_applied() + list(_lce_originals.keys()) + list(_experts_originals.keys())

    reset_names = []
    for name in names:
        if name in _experts_originals:
            original = _experts_originals.pop(name)
            try:
                from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

                ALL_EXPERTS_FUNCTIONS.register("grouped_mm", original)
                ALL_EXPERTS_FUNCTIONS._global_mapping.pop("bastile", None)
                logger.info(f"Reset patch: {name}")
                reset_names.append(name)
            except ImportError:
                pass
            continue
        if name in _lce_originals:
            module_path, class_name, original = _lce_originals.pop(name)
            module = _import_module(module_path)
            if module is not None:
                getattr(module, class_name).forward = original
                logger.info(f"Reset patch: {name}")
                reset_names.append(name)
            continue
        patch = registry.get(name)
        if patch and _reset_patch(patch):
            reset_names.append(name)

    return reset_names


def get_patched_ops() -> list[str]:
    """Get list of currently patched operations."""
    return get_registry().get_applied()
