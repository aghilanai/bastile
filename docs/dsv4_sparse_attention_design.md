# DeepSeek-V4 Sparse Attention on CuTile — Design (forward + backward, training)

Status: design only. Targets the HF `transformers` DSv4 training path
(`.venv/.../transformers/models/deepseek_v4/modeling_deepseek_v4.py`), which bastile
would patch the same way it patches cohere2_moe. Geometry throughout: **DeepSeek-V4-Flash**
(43 layers, hidden 4096, `num_attention_heads=64`, `num_key_value_heads=1`, `head_dim=512`,
`qk_rope_head_dim=64` interleaved, `q_lora_rank=1024`, `sliding_window=128`,
`compress_rates={CSA:4, HCA:128}`, `index_n_heads=64`, `index_head_dim=128`,
`index_topk=512`, `o_groups=8`, `o_lora_rank=1024`), batch **B=1**, **S=8192**.

Default 43-layer mix: layers 0–1 HCA, then alternating HCA/CSA → **22 HCA + 21 CSA**
(pure `sliding_attention` layers exist in the code but are not in the Flash default).
Every layer's *raw* KV attention is windowed at 128 (the model builds one
sliding-window causal mask for all layer types); long range flows only through
compressed entries.

## 1. Exact training-path dataflow (what we must match)

### 1.1 Shared attention body (`DeepseekV4Attention.forward`, training, no cache)

| step | op | shape (B=1, S=8192) |
|---|---|---|
| q_a | `q_a_proj` + RMSNorm | [S,4096] → [S,1024] (`q_residual`, also feeds indexer) |
| q_b | `q_b_proj` → per-head unweighted RMSNorm → interleaved partial RoPE (trailing 64 of 512) | [S,1024] → [1,64,S,512] |
| kv | `kv_proj` + RMSNorm + same RoPE | [S,4096] → [1,1,S,512]; **K==V, one shared head** |
| compressor | CSA/HCA emits `compressed_kv`, `block_bias`; concat on KV axis | kv → [1,1,S+T_c,512] |
| mask | sliding-window(128) causal [1,1,S,S] ⧺ `block_bias` [1,1,S,T_c] | [1,1,S,S+T_c] |
| eager attn | `repeat_kv` to 64 heads → QKᵀ·scale + mask, cat per-head **sink** logit, max-shift, softmax (drop sink col), dropout(0.0), PV | logits [1,64,S,S+T_c] |
| out rope | conjugate RoPE (`-sin`) at query positions on output rope slice (undoes V's rope) | [1,S,64,512] |
| o-proj | reshape [S,8,4096] → `o_a_proj` (grouped bmm, 8×[4096→1024]) → flatten [S,8192] → `o_b_proj` [8192→4096] | [S,4096] |

Eager materializes logits + probs at [64, 8192, S+T_c]: **10.6 GB bf16 per CSA layer**
(T_c=2048), computed **dense** — every non-top-k compressed entry and every
out-of-window raw key still gets a QKᵀ FLOP and a `-inf` add. This is the ~90% slice.

### 1.2 HCA compressor (`DeepseekV4HCACompressor`) — all differentiable

`kv_proj`,`gate_proj`: [S,4096]→[S,512] each. Windows of 128 → n_win=64:
`compressed[w] = RMSNorm( Σ_j softmax_fp32(gate_wj + position_bias_j) ⊙ kv_wj )`,
then interleaved RoPE at position `w·128` with the `compress` theta (yarn 160000).
Output [1,1,64,512]; `block_bias[t,w] = -inf` iff `w ≥ (t+1)//128` (else 0).

### 1.3 CSA compressor (`DeepseekV4CSACompressor`) — all differentiable

`kv_proj`,`gate_proj`: [S,4096]→[S,**1024**] (two series Ca‖Cb). Windows of 4 → n_win=2048.
Entry `w` = softmax-gated sum over **8 slots**: window `w-1`'s Ca (4) + window `w`'s Cb (4);
window 0's Ca half is zero-kv/`-inf`-gate. RMSNorm + RoPE at `w·4`. Output [1,1,2048,512].
`block_bias`: `-inf` everywhere except 0 at the indexer's valid top-k picks
(built by `scatter_` of constants — **carries no gradient**).

### 1.4 Indexer (`DeepseekV4Indexer` + `IndexerScorer`) — de-facto detached

Own two-series compressor at `index_head_dim=128` over the same 4-token windows →
`K^I` [1,2048,128]. Queries: `q_b_proj(q_residual)` → [1,S,64,128] + RoPE (compress theta).
Score (fp32): `I[t,s] = Σ_h (w_proj(h_t)[h]·64^-½) · ReLU(q_th·K^I_s)·128^-½`, i.e.
scores [S,64,2048] → weighted head-sum → [S,2048]. Future entries (`s ≥ (t+1)//4`)
masked `-inf`; `topk(512).indices`; picks still past the threshold → **-1** sentinel.

**Gradient flow / detach boundary**: the indexer's only consumed output is
`.topk().indices` (integer → non-differentiable) and `block_bias` is scatter-of-constants.
The scorer graph dangles and gets no gradient from the LM loss; there is **no auxiliary
indexer loss anywhere in the HF file**. Consequence: bastile may run the entire indexer
under `torch.no_grad()` — numerically identical, and it frees the [S,64,2048] fp32
activations. Top-k selection is *structurally* detached; only `compressed_kv` (§1.3)
carries gradient into the compressor/`kv_proj` path.

### 1.5 Effective sparsity per query (what a fused kernel actually touches)

- every layer: ≤128 raw keys (window) + 1 sink logit, single shared KV head;
- HCA: + up to 64 dense compressed entries (causal-threshold masked);
- CSA: + ≤512 gathered compressed entries (of 2048), indices per **token** (shared by all 64 heads).

## 2. What gets a CuTile kernel vs stays in torch

FLOPs are fwd, per layer, B=1, S=8192 (bwd ≈ 2×):

| piece | FLOPs / bytes | verdict |
|---|---|---|
| q_a/q_b/kv/o_a/o_b projections | ~1.75 TF, dense GEMMs | **torch/cuBLAS** — already near roofline |
| compressor `kv/gate_proj` GEMMs | HCA 68 GF, CSA 137 GF | **torch/cuBLAS** |
| softmax-gated pooling + RMSNorm + RoPE (compressor) | elementwise, ~50 MB | **torch autograd** (fuse later only if profiles say so) |
| eager attention core (CSA) | 11.3 TF dense + **10.6 GB** logits materialized | **Kernel A/B**: flash windowed + gather-sparse; drops to ~0.7 TF, zero logit materialization |
| eager attention core (HCA) | 11.3 TF dense (S×8256 logits) | **Kernel A**: window + 64 dense compressed → ~0.21 TF |
| indexer q_b GEMM | 137 GF | torch/cuBLAS |
| indexer scoring | 275 GF; naïve torch materializes [S,64,2048] **fp32 = 4.3 GB** | **Kernel D** (fused score, contest-style): output [S,2048] fp32 = 67 MB |
| top-k over [S,2048] → 512 | select only | **`torch.topk`** — batched radix select at S=8192 rows is throughput-fine; contest's custom CUDA top-k solved a *latency* problem (µs-scale decode) we don't have |
| masks (`block_bias`, sliding mask) | S×T_c materialization | **deleted** — masking becomes index arithmetic inside kernels |
| attention bwd dK/dV scatter | see §3.3 | **Kernel C** + reuse `ops/moe/routing.build_routing` |
| output conjugate RoPE, q/kv RoPE, RMSNorms | bandwidth-bound elementwise | reuse existing bastile interleaved-RoPE / RMSNorm CuTile ops (commit 25464a9) where they patch cleanly, else torch |

## 3. Kernel-by-kernel plan

All kernels share the FMHA recipe already validated in bastile's cuTile tuning
(25464a9 + NVIDIA fMHA recipe): logits pre-scaled by `log2(e)·scale`, `exp2`
fast-math online softmax, fp32 `(m, l, acc)` state, K-loop split into
"fully-inside" vs "boundary" tiles so masking `where`s only run on edge tiles,
base-2 LSE saved for backward. Sink handling (all kernels): after the K loop,
`l += exp2(sink_h·log2e − m)` — denominator only, no value contribution; matches
eager's cat-then-drop exactly (max-shift is algebraically absorbed by online softmax).

### A. HCA / sliding flash, fwd + bwd (dense windowed, kv_heads=1)

Forward grid: `(cdiv(S,TQ), B)`; per program a [TQ=64–128 rows? no —] **q-tile =
[64 heads × 512] for TQ query tokens**; with MQA the natural tile is
(heads on M): process TQ tokens sequentially or pack (TQ·64, 512) with TQ small.
Baseline choice: TQ=16 tokens/program, M-tile = 64 heads, loop over tokens —
K reuse: one [TILE_N,512] K tile serves all 64 heads (contest lesson: heads on
the MMA M axis, shared K). Segments per query: (1) window tiles
`[t−127, t]` (≤2 tiles of 128; boundary masking by position), (2) HCA compressed
segment: ≤64 entries, dense, masked by `w < (t+1)//128`, K from `compressed_kv`.
FLOPs ~0.21 TF; traffic dominated by Q+dO (0.54 GB each) → bandwidth-bound, ~1 ms-scale.

Backward: standard two-kernel FA2 split, no atomics:
- **dQ kernel**: parallel over q-tiles; recompute p from K/LSE, Δ=rowsum(dO⊙O) precomputed
  (tiny torch or fused); dQ owned by one program → deterministic.
- **dKV kernel**: parallel over K positions. Raw keys: key `s` is seen only by queries
  `t ∈ [s, s+127]` — a fixed 128-query band, loop in fixed order over (query tile × 64
  heads), fp32 accumulate, single write. Compressed entries (≤64): one program loops
  all queries with `t ≥ 128·(w+1)−1`… i.e. a suffix of queries — long loop but only
  64 entries total; fine. **dK+dV fused into one dKV buffer since K==V** (eager's
  `d(kv) = dK + dV` falls out of autograd; we emit the sum directly).
- **dsink_h** = −Σ_t p_sink(t,h)·Δ(t,h), accumulated per-program then fixed-order reduced.

### B. CSA gather-attention forward (top-512 of 2048 compressed + window + sink)

Grid: `(S, B)` — one program per query token (8192 programs ≫ SM count; the contest's
split-K + atomic barrier existed because decode had T≤2 tokens — **not needed here**).
Per program:
1. Load q tile [64, 512] (heads on M — exactly the contest layout, theirs was [16, 576]).
2. Window segment: dense K tiles as in Kernel A, same online softmax state.
3. Gather segment: load `topk_idx[t]` (512 int32), iterate BLOCK_N=64/128:
   `ct.gather(compressed_kv, (idx_col, dim_range))` — the 2-D gather-prologue pattern
   proven in `scripts/probe_cutile_gemm.py` and shipped in `ops/moe/experts.py` (F1).
   `-1` sentinels → `where(valid)` mask to `-inf` logits, gather clamped to row 0
   (contest trick). One gathered [BLOCK_N,512] tile feeds all 64 heads.
   Contest lesson (exp_6): pre-scan valid count and bound the loop —
   early queries have ≪512 valid picks (valid ≈ min(512,(t+1)//4)); average over
   S=8192 is ~438/512, so modest here, but free.
4. `l += sink`; write O[t] [64,512] bf16, LSE [64] fp32 (base-2).

FLOPs ≈ 0.69 TF/layer; gathered-K traffic ≈ (512+128)·512·2 B ·8192 ≈ 5.4 GB
(random 1 KB-row gathers out of a 2 MB `compressed_kv` — mostly L2-resident, good).

### C. CSA backward — deterministic dK/dV via counting sort

dQ mirrors Kernel A's dQ with the gather segment re-gathered per query (owner-writes,
deterministic). The hard part is **d(compressed_kv)**: entry `e` is hit by an
irregular, data-dependent set of queries. Atomics would be non-deterministic —
bastile's determinism bar (routing.py docstring) forbids that.

**Plan: reuse `build_routing` verbatim.** The CSA pick list *is* a top-k routing
problem: `top_k_index = topk_idx [S=8192, top_k=512]`, `num_experts = T_c = 2048`
(preprocess `where(idx<0, T_c, idx)` so `-1` becomes the existing ≥num_experts
EP-sentinel, which routing already drops with `inv_perm=-1` semantics).
- Sort size: **S·topk = 8192·512 = 4.19 M pairs** per (layer, batch). Counting sort
  cost ≈ 3 passes over 4.19 M int32 ≈ 50 MB traffic → ~30 µs-scale; buffers
  `perm/inv_perm/row_src` = 3×16.8 MB (+ tile padding ≤ 2048·TILE_M rows).
  `tile_e = 2048` → `tile_s = 64` per routing's existing heuristic; the scan kernel
  streams (nblocks × 2048) histograms — all within what routing.py already handles
  (it exists for 128 experts; 2048 bins needs a smoke test, listed as a risk).
- **dKV kernel** (gather-prologue GEMM over the padded tile-aligned layout, the exact
  `experts.py` F1/B0 pattern): one program per m-tile of sorted pairs; every m-tile
  lies inside one entry group, entry id resolved via
  `e = sum(offsets_padded ≤ tile_base)`. For each pair row: `t = row_src[m]`; load
  dO[t] and q[t] tiles [64,512], recompute `p_h = exp2(q_h·k_e·scale·log2e − lse_h)`,
  accumulate `dV_e += Σ_h p_h·dO_th` and `dK_e += Σ_h p_h·(q_h·(dO_th·?) …)` —
  concretely `dK_e += Σ_h p_h·(dO_th·v_e − Δ_th)·q_th·scale`; emit `dKV_e = dK_e + dV_e`
  once per entry in **fixed sorted order** (holes/-1 rows gather zeros). Bit-reproducible:
  no float atomics, group-internal order fixed by the deterministic sort.
  Cost ≈ 4.19 M pairs × 64 heads × 512 × ~8 flop ≈ 1.1 TF + q/dO re-gather traffic;
  q/dO rows are hit ~512×/token → L2-friendly if pairs are walked entry-major (they are).
- Raw-KV window dKV and dsink: same as Kernel A.
- `d(compressed_kv)` then flows into the torch-autograd compressor (§1.3) via a
  custom `torch.autograd.Function` boundary: forward consumes
  `(q, kv_raw, compressed_kv, topk_idx, sinks)`, backward returns
  `(dq, dkv_raw, dcompressed, None, dsinks)`.

**Indexer backward: none.** Scores are consumed only through integer indices (§1.4);
we wrap the whole indexer in `no_grad`. If a future recipe adds the DeepSeek-style
KL indexer loss, Kernel D's backward is a second gather-GEMM (dq_idx, dK^I, dw) over
the *dense* [S,2048] score grid — noted as future work, not in scope.

### D. Fused indexer scoring (forward-only, no_grad)

Contest indexer kernel, retargeted: per program a (q-tile × entry-tile), compute
`ReLU(q·K^Iᵀ)` on [64 heads] rows, multiply per-head weights, reduce heads in-register,
write [tile_S, tile_T] fp32 scores; apply causal `-inf` for `s ≥ (t+1)//4` in the
boundary tiles. Kills the 4.3 GB fp32 intermediate. bf16 inputs (not FP8 — see risks).
Then `torch.topk(scores, 512)` + the two `where` fixups in torch (cheap, exact-match
with eager selection semantics including `-1`).

## 4. What the contest kernels teach us — and what doesn't transfer

Transfers:
- **Heads on the MMA M axis, K shared across heads** (their H=16×576; ours 64×512 —
  even better MMA shape). Score kernel's ReLU-then-weighted-head-sum fusion maps 1:1.
- **Online softmax in log2 space** (pre-multiplied `scale·log2e`, `exp2`, base-2 LSE) —
  identical to bastile's CE/FMHA recipe.
- **NaN guard** for possibly-all-masked tiles (`m_new_safe = where(m==-inf, 0, m)`) —
  we hit the same case for early queries with 0 valid picks.
- **Never pre-scale bf16 Q** (bf16→fp32→bf16 round-trip compounds to ~3e-2 abs err over
  512-dot); scale fp32 logits post-dot.
- **Valid-count loop bounding** (exp_6): scan indices once, bound the gather loop.
- Empirical tile sweet spots as starting points: BLOCK_N=128 with num_stages=2
  (num_stages 1 and 3 both regressed; BLOCK_N×D×stages shmem wall), `.cg`/evict hints
  only for genuinely one-shot ≥tens-of-KB streams, `evict_last` on multi-CTA-shared Q.
- **Workload-aware fast paths**: their biggest indexer win was noticing half the traces
  need no top-k at all. Our analog: queries with `(t+1)//4 ≤ 512` (first 2048 tokens)
  select *everything* — the gather is the identity prefix; a dense-prefix fast path can
  skip index loads for the first quarter of an 8192-token sequence.
- **Process discipline** (see §5): one hypothesis per iteration, paired A/B, absolute
  latencies, log reverts.

Does not transfer:
- **Split-K + atomic spin barrier / monotonic counter**: exists only because decode has
  T≤2..8 query tokens and 147 idle SMs. Training S=8192 saturates the grid; also the
  barrier's spin `tl.load(volatile)` has no CuTile equivalent and adds a determinism
  liability. Drop entirely.
- **Paged KV cache, block tables, FP8 SOA per-row scales, −1-padded 2048 lists,
  passthrough dispatch on `max_seq_padded`**: inference cache machinery; training
  tensors are dense and contiguous.
- **Custom CUDA radix top-k**: latency fix for one-CTA-per-batch-row decode; batched
  `torch.topk` over [8192, 2048] is fine and keeps selection bit-identical to eager.
- **Triton constructs** (`tl.make_block_ptr`, `eviction_policy`, `cache_modifier`,
  `num_warps` sweeps): CuTile analogs are latency hints + `occupancy` + tile shapes;
  re-derive with ncu rather than porting flags.
- **bf16 partial accumulators**: their exp_12 shows it regressed even for them; we keep
  fp32 accum everywhere (also required for our tolerance bar).

## 5. Staged delivery, effort, expected impact

Baseline: DSv4-Flash-4L, seq 8192: **~970 ms/step, eager attention ≈ 90% (~870 ms)**;
biggest slice first. (4L default mix = HCA, CSA, HCA, CSA → 2 HCA + 2 CSA.)

| stage | deliverable | effort | expected step (4L/8192) |
|---|---|---|---|
| 0 | probes: `ct.gather` at [128,512] tiles from 2048-row table; `build_routing` smoke at num_experts=2048; per-piece profile of the 970 ms step (ncu + torch profiler) to confirm the 90% split | 1–2 d | — |
| 1 | **Kernel B fwd + C bwd (CSA core)** behind `torch.autograd.Function`; indexer left in torch (still 4.3 GB but works) | 4–6 d | ~970 → ~500–600 ms (CSA eager ≈ 2×270 ms → ~10–20 ms/layer fwd+bwd est.) |
| 2 | **Kernel A fwd+bwd (HCA + sliding)** — shares skeleton with B minus gather | 2–3 d | → ~180–280 ms |
| 3 | **Kernel D fused indexer scoring** + `no_grad` indexer + delete mask materialization | 1–2 d | → ~150–230 ms; −4.3 GB peak |
| 4 | tuning pass per §5.1 (tiles, occupancy, dense-prefix fast path, TQ packing) | 3–5 d | −20–40% on kernel time |

Numbers right of stage 1 are order-of-magnitude estimates (roofline: ~0.9 TF + ~15 GB
moved per layer fwd+bwd for CSA vs 34 TF + >40 GB eager); stage-0 profiling firms them up.

### 5.1 Optimization-loop process (from the 34.93×/37× contest loop)

Run stages 1–4 the way `auto-gpu-kernel` ran (its `CLAUDE.md` rules + 55-experiment log
produced the winning kernels): under `experiments/dsv4_attn/` keep one directory per
experiment with the kernel snapshot, `result.md`, and metrics; **one hypothesis per
iteration**; compare **absolute latencies** with paired same-device A/B (never
cross-run ratios); keep marginal changes only with a mechanism, not just statistics;
log reverts — their summary shows ~70% of attempts reverted, and the log is what
prevented re-trying dead axes. Every kept change carries ncu evidence
(`~/.claude/skills/ncu-report-skill`; same method as commit 25464a9: guided-analysis
limiter, one knob, keep-if-faster). Correctness gate per iteration: tolerance vs eager
fp32 reference + bit-reproducibility across two runs (sort-order determinism test, as
in MoE).

## 6. Risks and open questions

1. **Bit-matching eager is not achievable — tolerance-based testing.** Eager does bf16
   QKᵀ, adds the mask, max-shifts, softmaxes in (probably) fp32 after the fp32-sink cat
   promotion; a fused exp2 online softmax cannot reproduce those roundings. Bar:
   fwd max-abs-err ≲ 2e-2 at bf16 scale vs an fp32 eager reference, grads relative-err
   gated per-tensor, plus strict run-to-run bit-reproducibility of our own kernels.
   (Precedent: RoPE/RMSNorm in bastile are bit-exact; attention ops elsewhere are not.)
2. **`build_routing` at 2048 bins**: `tile_e=2048` → scatter kernel holds a
   (64×2048) one-hot fp32 tile for the rank prefix-sum; may need `tile_s` reduction or
   a two-level bin split (2048 = 32×64). Stage-0 probe; fallback is a segmented-sort
   variant of the same deterministic scheme.
3. **CuTile gather throughput** at 512-wide rows / 64-entry tiles is proven functional
   (probe + experts.py) but not yet profiled at attention shapes; if gather is the
   limiter, pre-gathering K per q-tile into a scratch (S·512·512·2B = staged) is the
   escape hatch — costs memory, keeps determinism.
4. **FP4 QAT on the indexer QK path** (per DSv4 release notes: indexer runs FP4 with QAT;
   HF file has no QAT hooks). If/when a QAT recipe lands, Kernel D must consume
   fake-quantized q/K^I; ReLU-after-dot ordering is unchanged, but the score kernel's
   input dtype and any per-tensor scales become recipe-dependent. Design D with a dtype
   template; no FP4 in v1.
5. **Sink + dropout**: `attention_dropout=0.0` default; if a recipe enables it, eager
   drops *after* softmax — our kernels would need a philox-seeded mask in fwd+bwd.
   Out of scope v1 (assert dropout==0, fall back to eager otherwise).
6. **Indexer no_grad assumption**: if training later adds the DeepSeek KL indexer loss,
   scorer backward becomes real (dense [S,2048] grid — easier than the sparse case, but
   new kernels). The `no_grad` wrap must be behind a flag.
7. **Memory of saved activations**: kernels save O + LSE + inputs instead of eager's
   probs; a CSA layer's saved set drops ~10.6 GB → ~1.2 GB, which may let users *turn
   off* gradient checkpointing — a second-order speedup not counted in §5.
8. **HCA long-tail loop in dKV** (suffix-of-queries per compressed entry, only ≤64
   programs) could straggle at longer S; split over query chunks with a fixed-order
   second-stage reduce (deterministic tree) if ncu shows tail latency.
9. **Chunked/streaming training** (cache-ful prefill with buffer/overlap state) is out
   of scope: bastile patches the stateless `past_key_values=None` path only, matching
   how HF trains.
