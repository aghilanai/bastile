"""Torch profiler run for North-Mini-Code (cohere2_moe) — shows where training time is spent.

Uses the real North-Mini-Code-1.0 geometry (hidden 2048, 128 experts, top-8,
vocab 262144) with a reduced layer count so a single GB200 can hold the
random-init model plus optimizer state.

    uv run python -m tests.benchmarks.e2e.north_mini_profile --layers 8 --seq-len 8192
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.profiler


def make_north_mini_config(num_layers: int = 8):
    """North-Mini-Code-1.0 config with a reduced layer count.

    Everything except `num_hidden_layers` matches the published checkpoint;
    `layer_types` / `mlp_layer_types` are re-derived by the config from
    `first_k_dense_replace=1` and `sliding_window_pattern=4`, which reproduces
    the checkpoint's dense-first, 3-sliding-1-full pattern.
    """
    from transformers.models.cohere2_moe.configuration_cohere2_moe import Cohere2MoeConfig

    return Cohere2MoeConfig(
        num_hidden_layers=num_layers,
        first_k_dense_replace=1,
        hidden_size=2048,
        intermediate_size=768,
        prefix_dense_intermediate_size=3072,
        num_experts=128,
        num_experts_per_tok=8,
        num_shared_experts=0,
        expert_selection_fn="sigmoid",
        norm_topk_prob=False,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        layer_norm_eps=1e-5,
        rope_theta=50000,
        sliding_window=4096,
        sliding_window_pattern=4,
        prefix_dense_sliding_window_pattern=1,
        max_position_embeddings=500000,
        vocab_size=262144,
        logit_scale=1.0,
        attention_bias=False,
        attention_dropout=0.0,
        use_cache=False,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=255001,
        tie_word_embeddings=False,
    )


def _step(model, optimizer, input_ids, labels):
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    outputs = model(input_ids=input_ids, labels=labels)
    outputs.loss.backward()
    if optimizer is not None:
        optimizer.step()


def main():
    parser = argparse.ArgumentParser(description="North-Mini (cohere2_moe) torch profiler")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup-iters", type=int, default=3)
    parser.add_argument("--profile-iters", type=int, default=3)
    parser.add_argument("--experts-impl", type=str, default="grouped_mm",
                        choices=["eager", "batched_mm", "grouped_mm"])
    parser.add_argument("--attn-impl", type=str, default="sdpa")
    parser.add_argument("--no-optimizer", action="store_true")
    parser.add_argument("--bastile", action="store_true",
                        help="Apply bastile cohere2_moe patches before profiling")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    if args.output is None:
        args.output = f"north_mini_{args.layers}l_profile.json"

    device = torch.device("cuda")
    config = make_north_mini_config(args.layers)
    config._attn_implementation = args.attn_impl
    config._experts_implementation = args.experts_impl
    dtype = torch.bfloat16

    if args.bastile:
        import bastile

        applied = bastile.apply(model_type="cohere2_moe")
        print(f"  bastile patches: {applied}")

    print(
        f"North-Mini {args.layers}L  seq_len={args.seq_len}  batch={args.batch_size}  "
        f"dtype={dtype}  experts={args.experts_impl}  attn={args.attn_impl}"
    )
    print(
        f"  hidden={config.hidden_size} experts={config.num_experts} top_k={config.num_experts_per_tok} "
        f"expert_inter={config.intermediate_size} vocab={config.vocab_size}"
    )

    from transformers.models.cohere2_moe.modeling_cohere2_moe import Cohere2MoeForCausalLM

    model = Cohere2MoeForCausalLM(config).to(device=device, dtype=dtype)
    model.train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params: {n_params / 1e9:.2f}B")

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
    timing_iters = 5
    for _ in range(timing_iters):
        _step(model, optimizer, input_ids, labels)
    end_evt.record()
    torch.cuda.synchronize()
    iter_ms = start_evt.elapsed_time(end_evt) / timing_iters
    toks = args.batch_size * args.seq_len
    print(f"\nWall clock: {iter_ms:.1f} ms/iter, {toks / iter_ms * 1000:,.0f} tokens/sec")
    print(f"Peak memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

    print(f"Profiling ({args.profile_iters} steps)…", flush=True)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        for _ in range(args.profile_iters):
            _step(model, optimizer, input_ids, labels)
        torch.cuda.synchronize()

    def _self_device(e):
        return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)

    def _fmt_us(us: float) -> str:
        if us >= 1_000_000:
            return f"{us / 1_000_000:.2f}s"
        if us >= 1_000:
            return f"{us / 1_000:.2f}ms"
        return f"{us:.1f}µs"

    key_avgs = prof.key_averages()
    sorted_avgs = sorted(key_avgs, key=_self_device, reverse=True)
    total_device_us = sum(_self_device(e) for e in key_avgs)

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
        dev_total = getattr(entry, "device_time_total", None) or getattr(entry, "cuda_time_total", 0)
        print(
            f"{name:<{col_w}} {entry.count:>6} {_fmt_us(self_us):>11} "
            f"{100 * self_us / max(total_device_us, 1):>5.1f}% {_fmt_us(dev_total):>11}"
        )
    print("─" * 116)
    print(f"Total self device time: {_fmt_us(total_device_us)} over {args.profile_iters} steps")

    output_path = Path(args.output)
    prof.export_chrome_trace(str(output_path))
    print(f"\nChrome trace written to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
