# cuTile / TileIR compiler (tileiras) bug report

**Reporter:** Aghilan Nathan (aghilann7@gmail.com), bastile project (github.com/aghilann/bastile)
**Date:** 2026-08-01

## Environment

- GPU: 2× NVIDIA GB200 (sm_100a), 189 GB
- Driver: 580.159.03 (CUDA 13.2), CUDA Toolkit 13.x
- `cuda-tile` (cuTile Python) 1.1.0, PyTorch 2.10.0+cu130, Python 3.12, Linux aarch64 6.8.0-1029-nvidia-64k
- All issues reproduce with `ct.launch` from Python; kernels are bf16/fp32 tile code written against the public `cuda.tile` API

All four issues were found while building production training kernels
(MoE expert GEMMs, fused attention, Sinkhorn hyper-connections). Minimal
reproducers are attached under `docs/tileir_repro/` (one self-contained
script per bug, verified on the environment above on 2026-08-01 — see
`docs/tileir_repro/README.md` for the exact measured behavior of each).

---

## Bug 1 — SIGSEGV / unbounded compile time: masked select on a gathered tile's MMA result

**Symptom.** A flash-attention-style kernel that (a) loads a 2-D K tile via
`ct.gather` with a row-index vector, (b) multiplies it against the query tile
with `ct.mma`, and (c) applies a masked select `ct.where(valid_mask, s,
-inf)` to the MMA result, crashes or blows up tileiras as a function of the
**gathered tile's row count** and the **head count H on the MMA M axis**.
Measured with the minimal repro (H=16, D=512, cold compiles):

| gathered tile shape (rows, cols=512) | tileiras behavior (H=16) |
|---|---|
| (32, 512) | compiles, ~4 s |
| (64, 512) | compiles, ~13 s |
| (128, 512) | **SIGSEGV after ~76 s** |

At H=64 (production head count) even the (32, 512) tile crashes: SIGSEGV
after ~7 min. The full production kernel showed the same pattern (64-row
tiles ~25-32 s, 128-row tiles >10 min then SIGSEGV).

Bisection with the attached repro sharpened the trigger relative to our first
diagnosis: the online-softmax chain is NOT required, and neither is the
infinity. The same gather + mma + `ct.where` select **without** any softmax
chain crashes identically (~78 s, rc -11), and replacing `-inf` with `-1e30`
still crashes. Controls that compile fine: a dense `ct.load` of the same
(128, 512) shape through the identical select + softmax chain (~1 s), and the
same gather + softmax chain **without** the masked select (~5 s). So the
trigger is gather × (masked select on the MMA result). The original
full-kernel bisection additionally found the blowup independent of
`opt_level` (3/2/1) and loop style (static or runtime-bounded).

*Correction to an earlier revision of this report:* the "(32, 512) segfaults
instantly" observation could not be reproduced on the current toolchain — at
H=16 it compiles in ~4 s and at H=64 the crash takes ~7 min, and behavior
does depend on H.

**Impact.** Forces sparse/gather attention kernels to 64-row K/V tiles,
halving the achievable tile size for top-k gathered attention (DeepSeek-V4-
style sparse attention). Full kernel: `src/bastile/ops/dsa_attention.py`.

**Repro:** `docs/tileir_repro/bug1_gather_softmax_tilesize.py`

---

## Bug 2 — Compile-time blowup from `ct.Constant` trip counts (fully-unrolled loops)

**Symptom.** Loops whose trip counts are `ct.Constant[int]` kernel parameters
are fully unrolled. For kernels with several such loops (chunked reductions ×
an MMA loop), tileiras receives megabyte-scale straight-line bodies:

- 1.3–2 MB cubins, 30–150 s compile per specialization;
- one variant (8 unrolled chunks × 6-MMA decomposed sweep + a second collapse
  sweep in the same body) **never terminates** — the attached repro verifies
  >900 s on a body whose rolled twin compiles in 3.2 s (in production, killed
  at 10+ CPU-minutes, 100% CPU; an OOM-killed tileiras surfaces to Python as
  `TileCompilerExecutionError: Return code -9`);
- additionally, combining a 32-wide mix MMA loop with a second rolled sweep
  over the same input in one kernel body is pathological **even with runtime
  trip counts** (repro case `runtime-fused-nmixp32`: >120 s; in production
  6+ minutes at -O3 *and* -O2), while the two halves compiled separately take
  0.8 s + fast.

Two repro-verified details: the fully-unrolled sweep **alone** is benign
(64 unrolled chunks × 6 MMAs, no second sweep: 1.3 s), and the blowup
requires the `latency=` load/store scheduling hints our production kernels
use — without the hints the same unrolled NCH=8 fused body compiles in
~16 s. It is the combination unroll × second sweep × latency hints.

**Workaround we use:** pass trip counts as runtime scalars (rolled loops).
This also collapses per-shape recompiles (one binary for all D / iteration
counts), at no measured runtime cost for our kernels. It would help authors a
lot if (a) the docs said loudly that `ct.Constant` implies full unroll, or
(b) tileiras applied an unroll budget instead of unrolling unconditionally.
Full kernel: `src/bastile/ops/hyper_connection.py` (`_hc_fwd` /
`_hc_collapse_fwd` and the module docstring's compile-time strategy notes).

**Repro:** `docs/tileir_repro/bug2_constant_unroll_blowup.py` (side-by-side:
ConstInt vs runtime-arg variant of the same kernel, with compile timings)

---

## Bug 3 — Hard codegen crash (exit 5): bf16 weight tile in an MMA-decomposition kernel at small mix width

**Symptom.** A backward kernel computing per-CTA weight-gradient partials via
MMA on a **bf16** parameter tile crashes tileiras in ~0.3 s with exit status 5
("failed to compile Tile IR program") **only when the mix width is 8**
(hc_mult=2 in our module); the identical kernel with mix width 32 (hc_mult=4)
or with fp32 parameters compiles and runs correctly (repro: 0.3 s crash vs
1.0 s / 1.4 s passes, each pass changing exactly one of the two knobs).

Bisection in the attached repro: the crash needs **all three** of (a) the
bf16 (8, 256) weight tile upcast to fp32 after load, (b) a `c * x`
scalar-broadcast term plus an 8-row broadcast-FMA linear path over the weight
tile's rows, and (c) a decomposed-bf16 `ct.mma` block consuming the same
activation tile. Removing any one of the three makes the bf16/width-8
configuration compile.

**Workaround we use:** upcast the parameters to fp32 on the host before
launch (bit-parity with our reference anyway). Full kernel:
`src/bastile/ops/hyper_connection.py` (`_hc_bwd_cols`).

**Repro:** `docs/tileir_repro/bug3_bf16_small_mma_exit5.py`

---

## Bug 4 — tileiras hang (>150 s watchdog) compiling a scatter kernel: trigger is the index dtype (int32 hangs, int64 compiles in 1.4 s)

**Symptom.** A counting-sort scatter kernel (one-hot prefix-sum ranking, ~60
lines, copied verbatim into the repro) at tile shape (tile_s=128, tile_e=128)
hangs tileiras **when the id input array is int32** — verified still
compiling when killed at 900 s — while the **identical kernel at the
identical shape with int64 ids compiles in 1.4 s**. Bisection across the
other knobs shows they are irrelevant: int32 hangs at S=16384 and S=32768 and
at grid sizes 8 and 148; int64 passes at all of them. Neighboring tile shapes
((64, 256), (8, 2048)) compile in ~4 s even with int32.

(128, 128) is exactly the shape our library picks for 128 experts; we never
hit the hang in production only because HuggingFace routers emit int64
`torch.topk` indices. We now defensively upcast int32 ids at the library
boundary.

**Impact.** Any user feeding int32 indices to a 128-bin scatter of this form
gets an unbounded compile with no diagnostic. The dtype-dependence should
make this easy to isolate in the specialization path.

**Repro:** `docs/tileir_repro/bug4_scatter_128x128_hang.py` (three cases:
int32 @ (128,128) → watchdog timeout; int64 @ (128,128) → ok ~1.4 s;
int32 @ (64,256) → ok ~4 s)

---

## Summary of asks

1. Bug 1: gather + masked select should compile at any legal tile shape, or
   fail fast with a diagnostic — never SIGSEGV.
2. Bug 2: unroll budget for `ct.Constant` trip counts, or a documented switch.
3. Bug 3: fix or diagnose the bf16 small-width MMA path.
4. Bug 4: int32-vs-int64 index dtype flips a (128,128) scatter kernel between
   a 1.4 s compile and an unbounded hang — the minimal delta should pinpoint
   the responsible specialization path.

We are happy to provide the full kernels, cubins, and Tile IR dumps for any
of these.
