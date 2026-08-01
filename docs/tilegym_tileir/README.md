# TileGym matmul — ground-truth Tile IR dumps (GB200 / sm_100, toolkit 13.2)

Raw Tile IR for NVIDIA TileGym's cuTile matmul kernels at our two benchmark
shapes, for line-by-line comparison against our XLA lowering's
`*.cuda_tile.txt` dumps.

## Provenance

- **Kernel source (byte-identical, unmodified):**
  `TileGym/src/tilegym/ops/cutile/matmul.py`
  (https://github.com/NVIDIA/TileGym/blob/main/src/tilegym/ops/cutile/matmul.py)
  — both kernels in that file: `_matmul_kernel` ("tiled") and
  `_static_persistent_matmul_kernel` ("persistent").
- **Frontend:** `cuda-tile` (cuTile Python) **1.1.0** → Tile IR bytecode via
  `CUDA_TILE_DUMP_BYTECODE`. TileGym's autotune wrapper needs
  `cuda.tile.tune` (absent in 1.1.0), so each sm_100 autotune config from
  `_matmul_autotune_configs()` / `_static_persistent_matmul_autotune_configs()`
  was launched directly with `ct.launch`, with the config's
  `num_ctas`/`occupancy` applied as kernel hints — exactly what TileGym's
  `exhaustive_search` path does.
- **Assembler consuming this bytecode:** `tileiras` release **13.2**, V13.2.78
  (CUDA toolkit 13.2) — same version our XLA pipeline's `tileiras` consumes.
- **Bytecode → text:** `cuda-tile-translate --cudatilebc-to-mlir` (built from
  the OSS cuda-tile dialect vendored in our XLA tree).
- **Hardware:** NVIDIA GB200 (sm_100), driver 580.159.03, PyTorch 2.10.0+cu130.
- Every config was executed and validated against `torch.matmul` in fp32
  (rel-err ~3e-4 f32 / ~2.8e-3 bf16, consistent with tf32/bf16 accumulate).

## Files

- `mlir/<variant>_<dtype>_<MxNxK>_cfg<i>.cuda_tile.mlir` — textual Tile IR.
- `bytecode/<same>.cutile` — the raw 13.2 bytecode (feed straight to
  `tileiras` to reproduce SASS).
- `results.jsonl` — per-config measured time / TFLOP/s / grid / rel-err.

The Tile IR is specialized on dtype + tile-size constants + hints only (M/N/K
are runtime tensor-view shapes), so each file is valid for any problem size —
the shape in the name records which benchmark's timing selected it.

## Measured results (20-iter avg after warmup)

### f32 1024×1024×1024 (fp32 in/out, tf32 tensor-core MMA, fp32 accumulate)

| variant | cfg | tiles M×N×K | num_ctas | grid | ms | TFLOP/s |
|---|---|---|---|---|---|---|
| **tiled (winner)** | **2** | **256×256×64** | **4** | 16 | **0.0099** | **217.6** |
| tiled | 0 | 128×128×32 | 1 | 64 | 0.0102 | 210.6 |
| tiled | 1 | 256×256×64 | 2 | 16 | 0.0148 | 145.2 |
| tiled | 3 | 512×256×64 | 2 | 8 | 0.0259 | 83.0 |
| persistent (best) | 0 | 128×512×64 | 4 | 16 | 0.0107 | 200.0 |
| persistent | 4 | 128×128×64 | 1 | 64 | 0.0108 | 198.4 |
| persistent | 3 | 256×256×128 | 2 | 16 | 0.0235 | 91.4 |
| persistent | 1 | 256×256×64 | 2 | 16 | 0.0252 | 85.2 |
| persistent | 2 | 256×256×64 | 1 | 16 | 1.0926 | 2.0 |

### bf16 4096×4096×4096 (bf16 in/out, fp32 accumulate)

| variant | cfg | tiles M×N×K | num_ctas | grid | ms | TFLOP/s |
|---|---|---|---|---|---|---|
| **tiled (winner)** | **3** | **512×256×64** | **2** | 128 | **0.0882** | **1559.0** |
| tiled | 1 | 256×256×64 | 2 | 256 | 0.0959 | 1433.0 |
| tiled | 0 | 128×128×32 | 1 | 1024 | 0.1151 | 1193.8 |
| tiled | 2 | 256×256×64 | 4 | 256 | 0.1723 | 797.7 |
| persistent (best) | 1 | 256×256×64 | 2 | 76 | 0.0938 | 1465.0 |
| persistent | 4 | 128×128×64 | 1 | 152 | 0.0948 | 1449.3 |
| persistent | 3 | 256×256×128 | 2 | 76 | 0.1074 | 1279.6 |
| persistent | 2 | 256×256×64 | 1 | 152 | 0.1898 | 724.0 |
| persistent | 0 | 128×512×64 | 4 | 38 | 0.1944 | 707.1 |

## What to look at when diffing against our lowering

Structural features of NVIDIA's IR (see e.g.
`mlir/tiled_f32_1024x1024x1024_cfg2.cuda_tile.mlir`, ~78 lines total):

1. **Hints on the entry:** `optimization_hints=<sm_100 = {num_cta_in_cga = N,
   occupancy = M}>` — the 2-CTA/4-CTA CGA hint is load-bearing for peak
   configs on Blackwell.
2. **`assume` facts before view construction:** pointer `div_by<16>`, shape
   `bounded<0,?>` + `div_by<16>`, leading stride `div_by<4>` — these feed
   TMA/vectorization legality. If our lowering emits views without these
   alignment/divisibility assumptions, tileiras must be conservative.
3. **View construction:** `make_tensor_view` with `strides=[?,1]` (unit inner
   stride visible in the type), then a `partition_view` with the tile shape
   and `padding_value = zero`; loads are `load_view_tko weak` indexed by tile
   coordinates, all threaded through a single `make_token`.
4. **Loop structure:** one `for` over K tiles carrying the fp32 accumulator as
   an `iter_values` arg — no unrolling in the IR (unroll decisions are left to
   tileiras), body is exactly load-A / load-B / `mmaf`.
5. **f32 path uses tf32 tensor cores:** `ftof tile<...xf32> -> tile<...xtf32>`
   on both operands before `mmaf` (fp32 accumulate). If our f32-1024³ lowering
   emits an fp32 `mmaf` without the tf32 conversion, that alone is roughly an
   order-of-magnitude MMA-throughput difference on sm_100 — the first thing to
   check for the "10× off" f32 gap.
