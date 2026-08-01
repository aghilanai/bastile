"""Single-GPU North-Mini-Code (cohere2_moe) sequence-length sweep.

Compares PyTorch (grouped_mm experts) against Bastile's fused CuTile path on
the real North-Mini-Code-1.0 geometry with a reduced layer count.

    uv run python -m tests.benchmarks.e2e.north_mini_seqlen --layers 8
"""

import argparse

from .common import (
    add_common_args,
    parse_seq_lens,
    plot_results,
    print_results,
    print_run_header,
    run_benchmark,
    run_suite,
)
from .north_mini_profile import make_north_mini_config

MODULE_PATH = "transformers.models.cohere2_moe.modeling_cohere2_moe"
MODEL_CLASS_NAME = "Cohere2MoeForCausalLM"
INSPECT_TARGETS = (
    ("RMSNorm:", "Cohere2MoeRMSNorm"),
    ("Experts:", "Cohere2MoeExperts"),
    ("RoPE:", "apply_rotary_pos_emb"),
)

PHASES = {
    "bastile": (
        "Bastile",
        lambda: __import__("bastile").apply(model_type="cohere2_moe"),
    ),
    "pytorch": ("PyTorch", None),
}


def run_one(**kwargs):
    return run_benchmark(
        module_path=MODULE_PATH,
        model_class_name=MODEL_CLASS_NAME,
        inspect_targets=INSPECT_TARGETS,
        create_message="North-Mini (cohere2_moe) model",
        **kwargs,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--experts-impl", type=str, default="grouped_mm")
    parser.add_argument("--attn-impl", type=str, default="sdpa")
    add_common_args(parser)
    args = parser.parse_args()

    seq_lens = parse_seq_lens(args.seq_lens)
    config = make_north_mini_config(args.layers)
    config._attn_implementation = args.attn_impl
    config._experts_implementation = args.experts_impl

    print_run_header(
        benchmark_title=f"North-Mini {args.layers}L Sequence Length Sweep: PyTorch vs Bastile",
        model_summary=(
            f"North-Mini-Code {args.layers}L "
            f"({config.hidden_size} hidden, {config.num_experts} experts top-{config.num_experts_per_tok}, "
            f"vocab {config.vocab_size})"
        ),
        batch_size=args.batch_size,
        warmup_iters=args.warmup_iters,
        duration_sec=args.duration_sec,
        seq_lens=seq_lens,
        extra_lines=[f"Experts impl: {args.experts_impl}  Attention: {args.attn_impl}"],
    )
    all_results = run_suite(
        config=config,
        phases=PHASES,
        seq_lens=seq_lens,
        run_one=run_one,
        batch_size=args.batch_size,
        warmup_iters=args.warmup_iters,
        duration_sec=args.duration_sec,
    )
    print_results(all_results, seq_lens)
    if not args.no_plot:
        plot_results(
            all_results=all_results,
            seq_lens=seq_lens,
            title_prefix=f"North-Mini-Code {args.layers}L E2E Training",
            filename_prefix=f"bench_north_mini_{args.layers}l",
            assets_dir=args.assets_dir,
        )


if __name__ == "__main__":
    main()
