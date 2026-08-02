# tileiras minimal reproducers

One self-contained script per bug of `../tileir_bug_report.md`. Each script
needs only `cuda.tile` + `torch` (no bastile imports). Run with no arguments
from the repo root:

```
CUDA_VISIBLE_DEVICES=0 uv run python docs/tileir_repro/bug1_gather_softmax_tilesize.py
```

Each case runs in a fresh subprocess (cuTile has no cross-process compile
cache, so every number below is a cold compile) with
`CUDA_TILE_COMPILER_TIMEOUT_SEC` set as a watchdog, so the pathological cases
terminate and print a verdict instead of hanging. A script ends with
`VERDICT: bug N REPRODUCED` when every case behaves as described.

All numbers below were measured on this environment on 2026-08-01:
NVIDIA GB200 (sm_100), driver 580.159.03, tileiras release 13.2 V13.2.78
(built 2026-03-20), `cuda-tile` 1.1.0, torch 2.10.0+cu130, Python 3.12,
aarch64. tileiras runs on the CPU; timings are `ct.launch` wall time (first
launch = compile) and vary a few percent with machine load. "rc -11" =
tileiras killed by SIGSEGV; "rc 5" = tileiras exit status 5; both surface as
`TileCompilerExecutionError`.

## bug1_gather_softmax_tilesize.py  (total runtime ~2 min)

Flash-attention inner block over a `ct.gather`ed K tile (H=16, D=512).
Trigger (sharper than the original report, see the corrections there): the
masked select `ct.where(valid, s, -inf)` applied to the MMA result of a
*gathered* tile. The softmax chain itself is NOT required.

| case | measured |
|---|---|
| rows32 (gather+mask+chain) | ok, 4.3 s |
| rows64 | ok, 12.5 s |
| rows128 | **tileiras SIGSEGV (rc -11) after 76.1 s** |
| rows128-dense (dense load control) | ok, 0.9 s |
| rows128-nomask (gather, no select control) | ok, 5.3 s |

Additional measurements (not in the default case list): the same kernel with
`H=64` (production head count) crashes rc -11 at BLOCK_G=32 after ~7 min 17 s
(run a single case directly, which skips the driver's watchdog:
`H=64 uv run python docs/tileir_repro/bug1_gather_softmax_tilesize.py rows32`);
mask+gather without the softmax chain crashes identically (~78 s); replacing
`-inf` with `-1e30` still crashes — it is the select, not the infinity.

## bug2_constant_unroll_blowup.py  (total runtime ~4.5 min)

One kernel body (chunked ssq + 6-term decomposed-bf16 MMA sweep, then a
second collapse sweep over the same input; fp32 activations, TILE_M=16,
TILE_K=256), compiled with `ct.Constant[int]` trip counts vs runtime-scalar
trip counts. The `latency=` load/store hints of the production kernel are
required for the blowup (without them the unrolled NCH=8 body compiles in
~16 s).

| case | measured |
|---|---|
| const-fused-nch8 (unrolled) | **compiler timeout: >120 s in-script; >900 s verified separately** |
| runtime-fused-nch8 (same body, rolled) | ok, 3.2 s |
| const-mixonly-nch64 (no 2nd sweep) | ok, 1.3 s (unroll alone is benign) |
| runtime-fused-nmixp32 | **compiler timeout: >120 s** (rolled 32-wide mix + 2nd sweep — the report's "combination" bullet) |

## bug3_bf16_small_mma_exit5.py  (total runtime ~15 s)

Distilled `_hc_bwd_cols` (hyper-connection backward column pass). Needs all
three of: bf16 weight tile upcast after load, `c * x` + 8-row broadcast-FMA
linear path, and the decomposed-bf16 MMA block on the same activation tile —
dropping any one of the three compiles fine.

| case | measured |
|---|---|
| bf16-nmixp8 | **tileiras exit 5 after 0.3 s** ("failed to compile Tile IR program") |
| fp32-nmixp8 (only dtype changed) | ok, 1.0 s |
| bf16-nmixp32 (only NMIXP changed) | ok, 1.4 s |

## bug4_scatter_128x128_hang.py  (total runtime ~3 min)

bastile's MoE `_scatter_kernel` verbatim (one-hot prefix-sum counting sort).
(TILE_S=128, TILE_E=128) is exactly the shape `_row_tiles_for` picks for 128
experts.

| case | measured |
|---|---|
| ts128-te128 | **compiler timeout: >120 s in-script; >900 s verified separately** |
| ts64-te256 | ok, 3.9 s |
| ts8-te2048 | ok, 3.3 s |


**Bug 4 update (2026-08-02):** bisection isolated the true trigger as the id
array dtype: int32 at (128,128) hangs (watchdog kill at 120/900 s); int64 at
the identical shape compiles in 1.4 s; S (16384/32768) and grid (8/148) are
irrelevant. The repro's three cases now demonstrate exactly this delta.
