"""Torch profiler run for DeepSeek-V4-Flash (deepseek_v4) — where training time is spent.

Uses the real DeepSeek-V4-Flash geometry (hidden 4096, 256 routed experts,
top-6, moe_inter 2048, one shared expert, vocab 129280, hc_mult 4 Sinkhorn
hyper-connections) with a reduced layer count so a single GB200 can hold the
random-init model. Every layer is MoE: 6 layers cost ~13 GB/layer of expert
weights in bf16 (~77 GB weights + the same again in grads), so the optimizer
is off by default and gradient checkpointing is available for long sequences.

Config choices for the reduced model (see make_dsv4_config):
  * mlp_layer_types: 1x "hash_moe" then 5x "moe" (checkpoint: 3x hash then 40x
    moe; we keep one hash layer so both router flavors are exercised).
  * layer_types: sliced from the checkpoint's compress_ratios pattern
    [0, 0, 4, 128, 4, 128, ...] -> sliding, sliding, CSA, HCA, CSA, HCA.
  * rope: yarn on the compress branch exactly as the checkpoint ships it.
  * attention: eager. V4 is eager-only in transformers 5.14 (FA caps head_dim
    at 256 < 512; SDPA can't carry the learnable sink; FlexAttention can't
    resize its BlockMask for the compressor's in-block KV concat), so
    `_supports_sdpa = False` and sdpa is rejected at model init.
  * the hash router's tid2eid buffer is zero-initialized (all tokens -> expert
    0); we randomize it after init so the hash layer sees a realistic load.

    uv run python -m tests.benchmarks.e2e.dsv4_profile --layers 6 --seq-len 4096 --no-optimizer
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import torch
import torch.profiler

# First 6 entries of the DeepSeek-V4-Flash checkpoint's compress_ratios
# pattern [0, 0, 4, 128, 4, 128, ... 4, 0] mapped through
# _COMPRESS_RATIO_TO_LAYER_TYPE (0 -> sliding, 4 -> CSA, 128 -> HCA).
_CHECKPOINT_LAYER_TYPES = [
    "sliding_attention",
    "sliding_attention",
] + ["compressed_sparse_attention", "heavily_compressed_attention"] * 32


def make_dsv4_config(num_layers: int = 6):
    """DeepSeek-V4-Flash config with a reduced layer count.

    Geometry (hidden 4096, 256 experts, top-6, moe_inter 2048, swiglu_limit
    10, routed_scaling 1.5, hc_mult 4, vocab 129280) matches the published
    checkpoint via the config class defaults. Per-layer schedules are given
    explicitly: mlp_layer_types = 1x hash_moe + (n-1)x moe, layer_types =
    the first n entries of the checkpoint's compress_ratios pattern.
    """
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

    return DeepseekV4Config(
        num_hidden_layers=num_layers,
        layer_types=_CHECKPOINT_LAYER_TYPES[:num_layers],
        mlp_layer_types=["hash_moe"] + ["moe"] * (num_layers - 1),
        # Checkpoint's rope_scaling (applied to the compress branch by
        # __post_init__; the main branch stays default rope, theta 10000).
        rope_parameters={
            "rope_type": "yarn",
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 65536,
        },
        use_cache=False,
    )


# ---------------------------------------------------------------------------
# Attribution helpers
# ---------------------------------------------------------------------------
# Kernel-class buckets for the fwd+bwd step. Every leaf CUDA kernel is put in
# exactly one bucket by name (first match wins).
_KERNEL_BUCKETS = (
    ("moe grouped GEMM", ("grouped",)),
    (
        "GEMM (dense: attn/shared/router/lm_head)",
        ("gemm", "cutlass", "nvjet", "sm100", "sm90", "tensorop", "splitk", "s16816", "wgrad", "dgrad", "matmul"),
    ),
    ("softmax (attention + compressor gates)", ("softmax",)),
    ("sort / index / gather / scatter / topk", ("sort", "radix", "cub", "scan", "index", "gather", "scatter",
                                                "histc", "cumsum", "topk", "bincount", "unique", "nonzero",
                                                "masked_", "embedding")),
    ("copy / memset / cat", ("copy", "memcpy", "memset", "cat_", "catarray", "fill")),
    ("reduction", ("reduce", "norm_", "welford")),
    ("elementwise", ("elementwise", "vectorized", "functor", "binary", "unary", "pointwise", "clamp", "sigmoid",
                     "silu", "mul", "add_", "div", "where", "compare")),
)


def _bucket_of(kernel_name: str) -> str:
    low = kernel_name.lower()
    for bucket, markers in _KERNEL_BUCKETS:
        if any(m in low for m in markers):
            return bucket
    return "other"


_COMPONENT_LABELS = "attention", "moe_router", "moe_experts", "shared_expert", "hyper_connections"


def _install_component_labels():
    """Wrap DSv4 submodule forwards in record_function ranges for attribution."""
    import transformers.models.deepseek_v4.modeling_deepseek_v4 as m

    targets = [
        (m.DeepseekV4Attention, "attention"),
        (m.DeepseekV4TopKRouter, "moe_router"),
        (m.DeepseekV4HashRouter, "moe_router"),
        (m.DeepseekV4Experts, "moe_experts"),
        (m.DeepseekV4MLP, "shared_expert"),
        (m.DeepseekV4HyperConnection, "hyper_connections"),
        (m.DeepseekV4HyperHead, "hyper_connections"),
    ]
    for cls, label in targets:
        orig = cls.forward

        def forward(self, *args, _orig=orig, _label=label, **kwargs):
            with torch.profiler.record_function(f"comp::{_label}"):
                return _orig(self, *args, **kwargs)

        cls.forward = forward


def _self_device(e):
    return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)


def _device_total(e):
    return getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)


def _fmt_us(us: float) -> str:
    if us >= 1_000_000:
        return f"{us / 1_000_000:.2f}s"
    if us >= 1_000:
        return f"{us / 1_000:.2f}ms"
    return f"{us:.1f}µs"


def _is_cuda_kernel(evt) -> bool:
    if _self_device(evt) <= 0:
        return False
    if getattr(evt, "device_type", None) != torch.autograd.DeviceType.CUDA:
        return False
    return not evt.key.startswith(("aten::", "autograd::", "cudaLaunch", "Optimizer", "ProfilerStep", "comp::"))


def print_kernel_class_attribution(prof, iters: int, header: str):
    """Bucket every leaf CUDA kernel of the profile by kernel-name class."""
    buckets: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    total = 0.0
    for evt in prof.key_averages():
        if not _is_cuda_kernel(evt):
            continue
        us = _self_device(evt) / iters
        total += us
        b = buckets[_bucket_of(evt.key)]
        b[0] += us
        b[1] += evt.count / iters
    print(f"\n{header} (device time per step)")
    print(f"{'kernel class':<44} {'time':>10} {'% dev':>7} {'launches':>9} {'avg':>9}")
    print("-" * 84)
    for name, (us, count) in sorted(buckets.items(), key=lambda kv: -kv[1][0]):
        print(f"{name:<44} {_fmt_us(us):>10} {100 * us / max(total, 1e-9):>6.1f}% {count:>9.0f} "
              f"{_fmt_us(us / max(count, 1e-9)):>9}")
    print("-" * 84)
    print(f"{'TOTAL':<44} {_fmt_us(total):>10}")
    return buckets, total


def print_component_attribution(prof, iters: int, header: str):
    """Sum device time under the comp:: record_function ranges (forward only)."""
    comp: dict[str, float] = defaultdict(float)
    calls: dict[str, float] = defaultdict(float)
    total = 0.0
    for evt in prof.key_averages():
        if _is_cuda_kernel(evt):
            total += _self_device(evt) / iters
        if evt.key.startswith("comp::"):
            comp[evt.key[len("comp::"):]] += _device_total(evt) / iters
            calls[evt.key[len("comp::"):]] += evt.count / iters
    labeled = sum(comp.values())
    print(f"\n{header} (device time per forward)")
    print(f"{'component':<28} {'time':>10} {'% fwd dev':>10} {'calls':>7}")
    print("-" * 60)
    for name in sorted(comp, key=lambda k: -comp[k]):
        print(f"{name:<28} {_fmt_us(comp[name]):>10} {100 * comp[name] / max(total, 1e-9):>9.1f}% "
              f"{calls[name]:>7.0f}")
    print(f"{'(unlabeled: embed/norm/lm_head/loss)':<28} {_fmt_us(max(total - labeled, 0.0)):>10} "
          f"{100 * max(total - labeled, 0.0) / max(total, 1e-9):>9.1f}%")
    print("-" * 60)
    print(f"{'TOTAL forward':<28} {_fmt_us(total):>10}")
    return comp, total


def _step(model, optimizer, input_ids, labels):
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    outputs = model(input_ids=input_ids, labels=labels)
    outputs.loss.backward()
    if optimizer is not None:
        optimizer.step()
    else:
        # Without an optimizer the bf16 grads (~ another copy of the 77 GB of
        # expert weights at 6 layers) would accumulate and stay live; drop them
        # so repeated steps profile at a stable footprint.
        model.zero_grad(set_to_none=True)


def main():
    parser = argparse.ArgumentParser(description="DeepSeek-V4-Flash (deepseek_v4) torch profiler")
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup-iters", type=int, default=2)
    parser.add_argument("--profile-iters", type=int, default=2)
    parser.add_argument("--experts-impl", type=str, default="grouped_mm",
                        choices=["eager", "batched_mm", "grouped_mm"])
    parser.add_argument("--attn-impl", type=str, default="eager",
                        help="V4 is eager-only in transformers 5.14 (FA head_dim cap, no SDPA sink support)")
    parser.add_argument("--no-optimizer", action="store_true",
                        help="Skip AdamW. Fp32 Adam state for 6 layers of 256 experts is ~310 GB and "
                             "cannot fit; this flag is effectively required at the default layer count.")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="Recompute layer forwards in backward; needed to fit long sequences.")
    parser.add_argument("--bastile", action="store_true",
                        help="Apply bastile deepseek_v4 patches before profiling")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    if args.output is None:
        args.output = f"dsv4_{args.layers}l_profile.json"

    device = torch.device("cuda")
    config = make_dsv4_config(args.layers)
    config._attn_implementation = args.attn_impl
    config._experts_implementation = args.experts_impl
    dtype = torch.bfloat16

    if args.bastile:
        import bastile

        applied = bastile.apply(model_type="deepseek_v4")
        print(f"  bastile patches: {applied}")

    print(
        f"DeepSeek-V4-Flash {args.layers}L  seq_len={args.seq_len}  batch={args.batch_size}  "
        f"dtype={dtype}  experts={args.experts_impl}  attn={args.attn_impl}  "
        f"grad_ckpt={args.gradient_checkpointing}"
    )
    print(
        f"  hidden={config.hidden_size} experts={config.n_routed_experts} top_k={config.num_experts_per_tok} "
        f"expert_inter={config.moe_intermediate_size} swiglu_limit={config.swiglu_limit} "
        f"hc_mult={config.hc_mult} sinkhorn_iters={config.hc_sinkhorn_iters} vocab={config.vocab_size}"
    )
    print(f"  layer_types={config.layer_types}")
    print(f"  mlp_layer_types={config.mlp_layer_types}")

    _install_component_labels()

    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4ForCausalLM

    model = DeepseekV4ForCausalLM(config).to(device=device, dtype=dtype)
    model.train()
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    # tid2eid ships zero-initialized (every token -> expert 0 six times). Give
    # the hash layer a realistic uniform load instead.
    torch.manual_seed(0)
    for layer in model.model.layers:
        gate = layer.mlp.gate
        if hasattr(gate, "tid2eid"):
            gate.tid2eid.copy_(
                torch.randint(0, config.n_routed_experts, gate.tid2eid.shape, device=gate.tid2eid.device)
            )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params: {n_params / 1e9:.2f}B  ({torch.cuda.memory_allocated() / 1e9:.1f} GB weights)")

    input_ids = torch.randint(0, config.vocab_size, (args.batch_size, args.seq_len), device=device, dtype=torch.long)
    labels = input_ids.clone()
    optimizer = None if args.no_optimizer else torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)

    print(f"\nWarm-up ({args.warmup_iters} steps)…", flush=True)
    for _ in range(args.warmup_iters):
        _step(model, optimizer, input_ids, labels)
    torch.cuda.synchronize()

    # Quick wall-clock timing before the profiler adds overhead.
    start_evt, end_evt = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start_evt.record()
    timing_iters = 3
    for _ in range(timing_iters):
        _step(model, optimizer, input_ids, labels)
    end_evt.record()
    torch.cuda.synchronize()
    iter_ms = start_evt.elapsed_time(end_evt) / timing_iters
    toks = args.batch_size * args.seq_len
    print(f"\nWall clock: {iter_ms:.1f} ms/iter, {toks / iter_ms * 1000:,.0f} tokens/sec")
    print(f"Peak memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

    print(f"Profiling ({args.profile_iters} fwd+bwd steps)…", flush=True)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        for _ in range(args.profile_iters):
            _step(model, optimizer, input_ids, labels)
        torch.cuda.synchronize()

    key_avgs = prof.key_averages()
    sorted_avgs = sorted(key_avgs, key=_self_device, reverse=True)
    total_device_us = sum(_self_device(e) for e in key_avgs if _is_cuda_kernel(e))

    col_w = 58
    print(f"\n{'─' * 116}")
    print(f"  Top-{args.top_k} ops by self CUDA time  (over {args.profile_iters} steps, seq_len={args.seq_len})")
    print(f"{'─' * 116}")
    print(f"{'Op':<{col_w}} {'Calls':>6} {'Self CUDA':>11} {'% dev':>6} {'CUDA total':>11}")
    print("─" * 116)
    for entry in sorted_avgs[: args.top_k]:
        name = entry.key
        if len(name) > col_w:
            name = name[: col_w - 1] + "…"
        self_us = _self_device(entry)
        print(
            f"{name:<{col_w}} {entry.count:>6} {_fmt_us(self_us):>11} "
            f"{100 * self_us / max(total_device_us, 1):>5.1f}% {_fmt_us(_device_total(entry)):>11}"
        )
    print("─" * 116)
    print(f"Total self device time: {_fmt_us(total_device_us)} over {args.profile_iters} steps")

    print_kernel_class_attribution(
        prof, args.profile_iters, f"Kernel-class attribution, full fwd+bwd step (seq {args.seq_len})"
    )

    output_path = Path(args.output)
    prof.export_chrome_trace(str(output_path))
    print(f"\nChrome trace written to: {output_path.resolve()}")

    # Forward-only pass for component attribution: the comp:: record_function
    # ranges only span module forwards, so backward kernels would show up as
    # "unlabeled" noise in a fwd+bwd profile. (Runs with grads enabled so the
    # forward matches the training forward; no backward is launched.)
    fwd_iters = max(args.profile_iters, 2)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    ) as fprof:
        for _ in range(fwd_iters):
            out = model(input_ids=input_ids, labels=labels)
            del out
        torch.cuda.synchronize()
    print_component_attribution(
        fprof, fwd_iters, f"Component attribution, FORWARD only (seq {args.seq_len})"
    )


if __name__ == "__main__":
    main()
