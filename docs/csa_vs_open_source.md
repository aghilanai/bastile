# bastile CSA forward vs open-source DeepSeek sparse-attention kernels

Benchmarked 2026-08-01 on GB200 (quiet windows, min-of-repeats, contended runs
excluded) against the MLSys 2026 FlashInfer contest winner
(github.com/Dogacel/DeepSeek-Sparse-Attention-Kernels, Triton). FlashInfer's
own reference was not run (their kernel beats it 37x on its own track, so the
contest kernel is the stronger open-source bar).

## What each kernel solves

| | contest kernel (Triton) | bastile `csa_attention_forward` (CuTile) |
|---|---|---|
| Regime | inference **decode**, T<=8 query tokens/call | **training prefill**, S=4k-8k queries |
| Heads | 16 (64 does not compile: 632 KB smem demand) | 64 in one pass |
| Semantics | gathered top-2048 only, no window, no sink | window-128 + top-512 + per-head sink, one online softmax |
| KV | paged (page 64), MLA ckv512+kpe64 | full-sequence compressed + raw window |
| LSE | base-2, emitted (matches ours to 9.5e-7) | base-2, emitted |
| Determinism | yes (fixed-order split combine) | yes |
| Backward | **none** | full deterministic dq/d_kv/d_comp/d_sink |
| Scale limit | split-kernel spin-barrier needs all CTAs in ONE wave: verified 144 CTAs OK, 256 **deadlocks** | arbitrary S |

Neither kernel can run the other's job as shipped.

## Head-to-head at the bastile prefill workload
(B=1, H=64, D=512, win128+top512, T_c=S/4, bf16; their kernel adapted via
union index lists, query chunking under the deadlock bound, CUDA graphs;
numerics cross-validated: both <=1.6e-2 vs fp32 eager, LSE agreement 9.5e-7.
TFLOP/s normalized on the true sparse FLOP count, identical numerator.)

| S | kernel | ms | useful TFLOP/s |
|---|---|---|---|
| 4096 | bastile CSA fwd (native, with sink) | 11.70 | 23.4 |
| 4096 | contest, shipped config | 22.71 | 12.1 |
| 4096 | contest, retuned NS=1/T=128 + CUDA graph | **2.86** | 95.7 |
| 8192 | bastile CSA fwd (native) | 28.88 | 21.4 |
| 8192 | contest, shipped config | 43.54 | 14.2 |
| 8192 | contest, retuned NS=1/T=128 + CUDA graph | **6.09** | 101.4 |

Their retuned time excludes +1.1-1.6 ms of torch preprocessing to build the
union lists (window+sink emulation), and their head-folding re-reads KV 4x
physically. Charged fairly, their engine is ~3-3.8x faster at identical
sparse work; raw kernel-vs-kernel 4.1-4.7x.

## Bottom line

- Shipped-vs-shipped on our workload, **bastile wins ~2x** (11.7 vs 22.7 ms)
  and is the only kernel with a training path at all.
- Re-tuned to its best config, **their Triton engine is 4.1-4.7x faster than
  our forward** at identical sparse work. The mechanism matches our own ncu
  diagnosis: we run 1 CTA/SM (131 KB smem, 6.3% active warps) with 64-row
  gather tiles; they run 4x the CTAs with 128-row pipelined gather tiles —
  exactly the tile shape that crashes tileiras for us (bug 1 in
  docs/tileir_bug_report.md). The compiler bug has a quantified perf cost.
- Their LSE convention matches ours, so a faster forward in their style could
  feed our existing deterministic backward unchanged. Roadmap items stolen
  from them for our forward: more/smaller CTAs (design doc §6.3
  split-with-deterministic-merge) and pipelined gathers; sink via post-hoc
  LSE fold.
- What they lack that we provide: backward (deterministic), window+sink
  fused in-kernel, 64-head amortization of each gathered KV row, arbitrary
  sequence length, HF/autograd integration.

Harness scripts preserved in the session scratchpad (bench_prefill_compare.py
etc.); regenerate via tests/benchmarks/kernel/dsa_attention.py for our side.
