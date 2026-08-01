"""Long-sequence capability benchmark for North-Mini-Code (cohere2_moe).

Batch size 1 (worst case), bf16, reduced layer count, walking sequence
lengths up to 262144 across four phases:

    pytorch      – unpatched HF (grouped_mm experts, materialised logits)
    bastile      – bastile.apply(moe_recompute=False)
    bastile_rc   – bastile.apply(moe_recompute=True): MoE experts drop their
                   gateup/inter/down_out activations and rebuild them in
                   backward (bit-identical gradients)
    bastile_rc_ckpt – bastile_rc + HF gradient_checkpointing_enable()

Each (phase, seq_len) cell records tokens/sec and peak GB; OOM is caught,
memory is cleared, and the sweep continues. Once a phase OOMs it is skipped
at every longer sequence (batch-1 memory is monotone in seq_len here).

    CUDA_VISIBLE_DEVICES=0 uv run python -m tests.benchmarks.e2e.north_mini_longseq --layers 8
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import torch

from ..utils import clear_cuda_state, get_peak_memory_gb, print_gpu_info, print_header
from .common import _is_oom_error, _reset_bastile, parse_seq_lens
from .north_mini_profile import make_north_mini_config

DEFAULT_SEQ_LENS = "16384,32768,65536,131072,262144"


def _apply_bastile(moe_recompute):
    import bastile

    bastile.apply(model_type="cohere2_moe", moe_recompute=moe_recompute)


# phase_key -> (display name, patch fn or None, use HF gradient checkpointing)
PHASES: dict[str, tuple[str, object | None, bool]] = {
    "pytorch": ("PyTorch", None, False),
    "bastile": ("Bastile", lambda: _apply_bastile(False), False),
    "bastile_rc": ("Bastile+recompute", lambda: _apply_bastile(True), False),
    "bastile_rc_ckpt": ("Bastile+recompute+ckpt", lambda: _apply_bastile(True), True),
}


@dataclass
class LongSeqResult:
    tokens_per_sec: float
    avg_iter_ms: float
    peak_memory_gb: float
    iterations: int
    final_loss: float


def _run_phase(
    *,
    config,
    seq_len: int,
    display_name: str,
    grad_ckpt: bool,
    batch_size: int,
    warmup_iters: int,
    duration_sec: float,
    fused_adamw: bool,
) -> LongSeqResult:
    clear_cuda_state()
    from transformers.models.cohere2_moe.modeling_cohere2_moe import Cohere2MoeForCausalLM

    print(f"\n[{display_name}] seq_len={seq_len} (grad_ckpt={grad_ckpt})", flush=True)
    device = torch.device("cuda")
    # Build directly on the GPU (fp32 init, then downcast) — a CPU init of a
    # multi-billion-parameter random model costs minutes per phase.
    with torch.device(device):
        model = Cohere2MoeForCausalLM(config)
    model = model.to(torch.bfloat16)
    model.train()
    if grad_ckpt:
        model.gradient_checkpointing_enable()

    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device, dtype=torch.long)
    labels = input_ids.clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=fused_adamw)

    def step() -> float:
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=input_ids, labels=labels).loss
        loss.backward()
        optimizer.step()
        return float(loss.detach().item())

    try:
        clear_cuda_state()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(warmup_iters):
            final_loss = step()
        torch.cuda.synchronize()

        start = time.perf_counter()
        iterations = 0
        while True:
            final_loss = step()
            iterations += 1
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if elapsed >= duration_sec:
                break

        peak_memory_gb = get_peak_memory_gb()
        avg_iter_ms = (elapsed / iterations) * 1000.0
        tokens_per_sec = (batch_size * seq_len * iterations) / elapsed
    finally:
        # Free everything even on OOM: params first (model.cpu() releases the
        # big slabs), then optimizer state and inputs.
        model = model.cpu()
        del optimizer, input_ids, labels, model
        clear_cuda_state()

    if not torch.isfinite(torch.tensor(final_loss)):
        raise RuntimeError(f"[{display_name}] seq_len={seq_len}: non-finite loss {final_loss}")
    print(
        f"[{display_name}] seq_len={seq_len}: {tokens_per_sec:,.0f} tok/s, "
        f"{avg_iter_ms:.0f} ms/iter, peak {peak_memory_gb:.1f} GB, loss {final_loss:.3f}",
        flush=True,
    )
    return LongSeqResult(tokens_per_sec, avg_iter_ms, peak_memory_gb, iterations, final_loss)


def run_sweep(*, config, seq_lens, batch_size, warmup_iters, duration_sec, fused_adamw, phase_keys):
    results: dict[str, dict[int, LongSeqResult | None]] = {key: {} for key in phase_keys}
    oomed: set[str] = set()

    for seq_len in seq_lens:
        for phase_key in phase_keys:
            display_name, patch_fn, grad_ckpt = PHASES[phase_key]
            if phase_key in oomed:
                print(f"\n[{display_name}] seq_len={seq_len} -> skipped (OOM at a shorter sequence)")
                results[phase_key][seq_len] = None
                continue

            _reset_bastile()
            if patch_fn is not None:
                patch_fn()
            try:
                result = _run_phase(
                    config=config,
                    seq_len=seq_len,
                    display_name=display_name,
                    grad_ckpt=grad_ckpt,
                    batch_size=batch_size,
                    warmup_iters=warmup_iters,
                    duration_sec=duration_sec,
                    fused_adamw=fused_adamw,
                )
            except Exception as exc:
                clear_cuda_state()
                if not _is_oom_error(exc):
                    raise
                print(f"[{display_name}] seq_len={seq_len} -> OOM")
                result = None
                oomed.add(phase_key)
            finally:
                _reset_bastile()
            results[phase_key][seq_len] = result

    return results


def print_longseq_results(results, seq_lens, phase_keys) -> None:
    width = 118
    names = {key: PHASES[key][0] for key in phase_keys}

    def _cell(result: LongSeqResult | None) -> str:
        if result is None:
            return "OOM"
        return f"{result.tokens_per_sec:,.0f} / {result.peak_memory_gb:.1f}GB"

    print("\n" + "=" * width)
    print("  RESULTS — tokens/sec / peak GB   (batch=1, OOM = did not fit)")
    print("=" * width)
    header = f"{'seq_len':>10}" + "".join(f"{names[key]:>26}" for key in phase_keys)
    print(header)
    print("  " + "-" * (width - 4))
    for seq_len in seq_lens:
        row = f"{seq_len:>10}"
        for key in phase_keys:
            row += f"{_cell(results[key].get(seq_len)):>26}"
        print(row)

    print("\n" + "=" * width)
    print("  MAX TRAINABLE SEQUENCE LENGTH (batch=1)")
    print("=" * width)
    for key in phase_keys:
        fit = [seq_len for seq_len in seq_lens if results[key].get(seq_len) is not None]
        best = f"{max(fit):,}" if fit else f"< {min(seq_lens):,}"
        print(f"  {names[key]:<26} {best}")
    print("=" * width)


def main():
    parser = argparse.ArgumentParser(description="North-Mini long-sequence capability benchmark")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup-iters", type=int, default=2)
    parser.add_argument("--duration-sec", type=float, default=6.0)
    parser.add_argument("--seq-lens", type=str, default=DEFAULT_SEQ_LENS)
    parser.add_argument("--attn-impl", type=str, default="sdpa")
    parser.add_argument("--fused-adamw", action="store_true", help="use torch fused AdamW")
    parser.add_argument(
        "--phases",
        type=str,
        default=",".join(PHASES),
        help=f"comma-separated subset of: {','.join(PHASES)}",
    )
    args = parser.parse_args()

    seq_lens = parse_seq_lens(args.seq_lens)
    phase_keys = [key.strip() for key in args.phases.split(",") if key.strip()]
    unknown = [key for key in phase_keys if key not in PHASES]
    if unknown:
        raise SystemExit(f"unknown phases: {unknown} (valid: {list(PHASES)})")

    config = make_north_mini_config(args.layers)
    config._attn_implementation = args.attn_impl
    config._experts_implementation = "grouped_mm"

    print_header(f"North-Mini {args.layers}L Long-Sequence Capability (batch={args.batch_size})", width=118)
    print_gpu_info()
    print(
        f"Model: North-Mini-Code {args.layers}L ({config.hidden_size} hidden, "
        f"{config.num_experts} experts top-{config.num_experts_per_tok}, vocab {config.vocab_size})"
    )
    print(f"Sequence lengths: {seq_lens}")
    print(f"Phases: {phase_keys}")
    print(f"Warmup {args.warmup_iters} iters, timed {args.duration_sec:.0f}s, fused AdamW: {args.fused_adamw}")

    results = run_sweep(
        config=config,
        seq_lens=seq_lens,
        batch_size=args.batch_size,
        warmup_iters=args.warmup_iters,
        duration_sec=args.duration_sec,
        fused_adamw=args.fused_adamw,
        phase_keys=phase_keys,
    )
    print_longseq_results(results, seq_lens, phase_keys)


if __name__ == "__main__":
    main()
