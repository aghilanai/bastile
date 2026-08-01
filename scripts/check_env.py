"""Environment gate for the cohere2_moe work.

Verifies Blackwell + CUDA 13.1+ + torch 2.9+, compiles a trivial CuTile kernel
end to end, and confirms the cohere2_moe model class and experts registry are
importable. Run with ``uv run python -m scripts.check_env``.
"""

import sys

import torch


def _fail(msg: str) -> None:
    print(f"FAIL: {msg}")
    sys.exit(1)


def check_hardware() -> None:
    if not torch.cuda.is_available():
        _fail("CUDA is not available to PyTorch")

    major, minor = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"torch          : {torch.__version__} (cuda {torch.version.cuda})")
    print(f"device         : {name}")
    print(f"compute cap    : sm_{major}{minor}")
    print(f"device memory  : {total_gb:.1f} GiB")
    print(f"device count   : {torch.cuda.device_count()}")

    if major < 10:
        _fail(f"need Blackwell (sm_100+), got sm_{major}{minor}. Refusing to fall back silently.")
    if tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2]) < (2, 9):
        _fail(f"need torch >= 2.9, got {torch.__version__}")


def check_cutile() -> None:
    import cuda.tile as ct

    ConstInt = ct.Constant[int]

    @ct.kernel
    def _smoke(x, y, out, TILE: ConstInt):
        # NOTE: cuda.tile `index=` is in tile coordinates, not element offsets.
        i = ct.bid(0)
        a = ct.load(x, index=(i,), shape=(TILE,), padding_mode=ct.PaddingMode.ZERO)
        b = ct.load(y, index=(i,), shape=(TILE,), padding_mode=ct.PaddingMode.ZERO)
        ct.store(out, index=(i,), tile=a + b, allow_tma=False)

    n, tile = 4096, 256
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    ct.launch(torch.cuda.current_stream(), (n // tile,), _smoke, (x, y, out, tile))
    torch.cuda.synchronize()
    torch.testing.assert_close(out, x + y)
    print(f"cuda.tile      : {getattr(ct, '__version__', 'unknown')} (trivial kernel compiled + verified)")


def check_model() -> None:
    import transformers
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
    from transformers.models.cohere2_moe import modeling_cohere2_moe
    from transformers.models.cohere2_moe.configuration_cohere2_moe import Cohere2MoeConfig

    print(f"transformers   : {transformers.__version__}")
    print(f"cohere2_moe    : {modeling_cohere2_moe.__name__} OK")
    print(f"experts impls  : {sorted(ALL_EXPERTS_FUNCTIONS.valid_keys())}")

    cfg = Cohere2MoeConfig(
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=128,
        num_experts=8,
        num_experts_per_tok=2,
        vocab_size=512,
    )
    model = modeling_cohere2_moe.Cohere2MoeForCausalLM(cfg)
    print(f"tiny model     : {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
    print(f"experts impl   : {cfg._experts_implementation!r} (default)")


if __name__ == "__main__":
    check_hardware()
    check_cutile()
    check_model()
    print("\nEnvironment OK.")
