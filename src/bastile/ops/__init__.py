"""
Bastile Operations - kernel implementations with backward passes.

Supported models:
- Qwen3: RMSNorm (CuTile), SwiGLU (CuTile), RoPE (CuTile),
         Fused Linear Cross-Entropy (CuTile)
- Gemma4: RMSNorm (CuTile)
- Cohere2Moe: RMSNorm (CuTile), interleaved RoPE (CuTile),
              Fused Linear Cross-Entropy (CuTile)
- DeepseekV4: RMSNorm (CuTile), clamped SwiGLU shared-expert MLP (CuTile),
              Fused Linear Cross-Entropy (CuTile)

This module automatically registers all available patches when imported.
"""

from . import (
    fused_linear_cross_entropy,  # CuTile Fused Linear Cross-Entropy
    rms_norm,  # CuTile RMSNorm (persistent fwd + persistent bwd)
    rope,  # CuTile RoPE
    rope_interleaved,  # CuTile RoPE (Cohere-style interleaved layout)
    swiglu,  # CuTile SwiGLU
)

__all__ = ["fused_linear_cross_entropy", "rms_norm", "rope", "rope_interleaved", "swiglu"]
