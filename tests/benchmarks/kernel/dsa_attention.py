"""Micro-benchmark: CuTile CSA gather-attention fwd (+bwd) vs eager CSA core.

Compares `bastile.ops.dsa_attention.csa_attention_forward` (and the
`csa_attention` autograd op, forward + full backward) against the exact eager
computation it replaces (materialized [B, 64, S, S + T_c] logits: QK^T +
mask + sink cat + softmax + PV) at DeepSeek-V4-Flash attention geometry:
64 heads, head_dim 512, single KV head (K == V), sliding window 128,
T_c = S/4 compressed entries, top-512 gathered per query, per-head sink.

Reports device time and peak memory delta. The eager slice is the ~90% cost
center of the DSv4 training step (design doc §5); at S=8192 it materializes
~10.6 GB of bf16 logits per CSA layer forward — and autograd saves the probs,
so the fwd+bwd peak is far larger still.

    CUDA_VISIBLE_DEVICES=0 uv run python -m tests.benchmarks.kernel.dsa_attention
    ... --seqlens 4096 8192 --iters 20 [--backward] [--skip-eager]
"""

import argparse

import torch

from bastile.ops.dsa_attention import csa_attention, csa_attention_forward, eager_csa_reference
from tests.benchmarks.utils import print_gpu_info

H, D, WINDOW, TOPK, RATE = 64, 512, 128, 512, 4  # DeepSeek-V4-Flash


def make_inputs(S, B=1, seed=0, dtype=torch.bfloat16):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    T_c = S // RATE
    q = torch.randn(B, H, S, D, device="cuda", dtype=dtype, generator=gen)
    kv = torch.randn(B, 1, S, D, device="cuda", dtype=dtype, generator=gen)
    comp = torch.randn(B, 1, T_c, D, device="cuda", dtype=dtype, generator=gen)
    sinks = torch.randn(H, device="cuda", dtype=torch.float32, generator=gen)

    scores = torch.rand(B, S, T_c, device="cuda", generator=gen)
    thresh = (torch.arange(S, device="cuda") + 1) // RATE
    future = torch.arange(T_c, device="cuda")[None, None, :] >= thresh[None, :, None]
    scores = scores.masked_fill(future, float("-inf"))
    top = scores.topk(min(TOPK, T_c), dim=-1)
    idx = torch.where(top.values.isinf(), torch.full_like(top.indices, -1), top.indices).int()
    return q, kv, comp, idx, sinks


def time_fn(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1e3  # us


def peak_mem(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 1e9


def bench_backward(seqlens, iters, skip_eager):
    """fwd+bwd rows: csa_attention (autograd op) vs eager bf16 autograd."""
    print(f"\nCSA fwd+bwd, B=1 H={H} D={D} window={WINDOW} topk={TOPK} T_c=S/{RATE} bf16")
    rows = []
    for S in seqlens:
        q, kv, comp, idx, sinks = make_inputs(S)
        dout = torch.randn_like(q.transpose(1, 2))  # (B, S, H, D), the kernel's o layout

        def cutile_fb():
            qq, kk, cc = (x.detach().requires_grad_(True) for x in (q, kv, comp))
            ss = sinks.detach().requires_grad_(True)
            out = csa_attention(qq, kk, cc, idx, ss, window=WINDOW)
            torch.autograd.backward(out, dout)

        cutile_us = time_fn(cutile_fb, iters)
        cutile_gb = peak_mem(cutile_fb)

        if skip_eager:
            print(f"  S={S:5d}: cutile {cutile_us / 1e3:9.2f} ms fwd+bwd, peak +{cutile_gb:.2f} GB")
            continue

        def eager_fb():
            qq, kk, cc = (x.detach().requires_grad_(True) for x in (q, kv, comp))
            ss = sinks.detach().requires_grad_(True)
            out = eager_csa_reference(qq, kk, cc, idx, ss, window=WINDOW, upcast=False)
            torch.autograd.backward(out, dout)

        eager_gb = peak_mem(eager_fb)
        eager_us = time_fn(eager_fb, max(iters // 4, 3))

        rows.append((S, eager_us, cutile_us, eager_gb, cutile_gb))
        print(
            f"  S={S:5d} (T_c={S // RATE}): eager {eager_us / 1e3:8.2f} ms / peak +{eager_gb:6.2f} GB | "
            f"cutile {cutile_us / 1e3:8.2f} ms / peak +{cutile_gb:5.2f} GB | "
            f"speedup {eager_us / cutile_us:5.1f}x, mem {eager_gb / max(cutile_gb, 1e-9):5.1f}x"
        )
        del q, kv, comp, idx, sinks, dout
        torch.cuda.empty_cache()

    if rows:
        print("\n| S | eager fwd+bwd | cutile fwd+bwd | speedup | eager peak | cutile peak |")
        print("|---|---|---|---|---|---|")
        for S, e_us, c_us, e_gb, c_gb in rows:
            print(
                f"| {S} | {e_us / 1e3:.2f} ms | {c_us / 1e3:.2f} ms | {e_us / c_us:.1f}x | "
                f"+{e_gb:.2f} GB | +{c_gb:.2f} GB |"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqlens", type=int, nargs="+", default=[4096, 8192])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--skip-eager", action="store_true", help="only time the CuTile kernel")
    ap.add_argument("--backward", action="store_true", help="also benchmark fwd+bwd (autograd op)")
    args = ap.parse_args()

    print_gpu_info()
    print(f"\nCSA fwd, B=1 H={H} D={D} window={WINDOW} topk={TOPK} T_c=S/{RATE} bf16")
    rows = []
    for S in args.seqlens:
        q, kv, comp, idx, sinks = make_inputs(S)
        T_c = S // RATE

        cutile_us = time_fn(lambda: csa_attention_forward(q, kv, comp, idx, sinks, window=WINDOW), args.iters)
        cutile_gb = peak_mem(lambda: csa_attention_forward(q, kv, comp, idx, sinks, window=WINDOW))

        if args.skip_eager:
            print(f"  S={S:5d}: cutile {cutile_us:9.1f} us, peak +{cutile_gb:.2f} GB")
            continue

        # bf16 eager (what the model actually runs) — logits kept in bf16.
        def eager_fn():
            return eager_csa_reference(q, kv, comp, idx, sinks, window=WINDOW, upcast=False)

        eager_gb = peak_mem(eager_fn)
        eager_us = time_fn(eager_fn, max(args.iters // 4, 3))

        logits_gb = 1 * H * S * (S + T_c + 1) * 2 / 1e9
        rows.append((S, eager_us, cutile_us, eager_gb, cutile_gb))
        print(
            f"  S={S:5d} (T_c={T_c}): eager {eager_us / 1e3:8.2f} ms / peak +{eager_gb:6.2f} GB "
            f"(logits alone {logits_gb:.1f} GB) | cutile {cutile_us:8.1f} us / peak +{cutile_gb:5.3f} GB | "
            f"speedup {eager_us / cutile_us:7.1f}x, mem {eager_gb / max(cutile_gb, 1e-9):6.0f}x"
        )
        del q, kv, comp, idx, sinks
        torch.cuda.empty_cache()

    if rows:
        print("\n| S | eager fwd | cutile fwd | speedup | eager peak | cutile peak |")
        print("|---|---|---|---|---|---|")
        for S, e_us, c_us, e_gb, c_gb in rows:
            print(
                f"| {S} | {e_us / 1e3:.2f} ms | {c_us:.1f} us | {e_us / c_us:.1f}x | +{e_gb:.2f} GB | +{c_gb:.3f} GB |"
            )

    if args.backward:
        bench_backward(args.seqlens, args.iters, args.skip_eager)


if __name__ == "__main__":
    main()
