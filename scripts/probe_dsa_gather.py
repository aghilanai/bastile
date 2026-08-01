"""Probe: CuTile gather throughput at DSv4 CSA attention shapes.

Kernel B (docs/dsv4_sparse_attention_design.md) gathers, per query token, up to
512 rows of 512-wide bf16 compressed KV out of a 2048-row table (2 MB — mostly
L2-resident), shared by all 64 heads. Before building the full attention kernel
this measures whether `ct.gather` at those shapes moves bytes fast enough to
not be the limiter, versus a dense `ct.load` of the same volume.

Both kernels stream the same nominal volume per program (TOPK x D bf16, 512 KB)
and reduce it to a (1, D) sum so the loads cannot be dead-code eliminated.

Run: CUDA_VISIBLE_DEVICES=0 uv run python -m scripts.probe_dsa_gather
"""

import cuda.tile as ct
import torch

ConstInt = ct.Constant[int]
PAD_ZERO = ct.PaddingMode.ZERO


@ct.kernel
def _gather_stream(
    table,  # (N, D) bf16 compressed KV table
    idx,  # (S, TOPK) int32 per-query gather lists
    out,  # (S, D) bf16 reduction sink
    TOPK: ConstInt,
    D: ConstInt,
    BLOCK_N: ConstInt,
):
    t = ct.bid(0)
    col = ct.reshape(ct.arange(D, dtype=ct.int32), (1, D))
    acc = ct.zeros((1, D), dtype=ct.float32)
    for g in range(ct.cdiv(TOPK, BLOCK_N)):
        rows = ct.load(idx, index=(t, g), shape=(1, BLOCK_N), padding_mode=PAD_ZERO)
        rows = ct.reshape(rows, (BLOCK_N, 1))
        k = ct.gather(table, (rows, col), check_bounds=True, padding_value=0.0)
        acc = ct.add(acc, ct.sum(ct.astype(k, ct.float32), axis=0, keepdims=True))
    ct.store(out, index=(t, 0), tile=ct.astype(acc, out.dtype), allow_tma=False)


@ct.kernel
def _dense_stream(
    table,  # (N, D) bf16
    out,  # (S, D) bf16 reduction sink
    TOPK: ConstInt,
    D: ConstInt,
    BLOCK_N: ConstInt,
    N_TILES_TABLE: ConstInt,
):
    t = ct.bid(0)
    acc = ct.zeros((1, D), dtype=ct.float32)
    for g in range(ct.cdiv(TOPK, BLOCK_N)):
        blk = (t + g) % N_TILES_TABLE  # walk the table, same volume as the gather
        k = ct.load(table, index=(blk, 0), shape=(BLOCK_N, D), padding_mode=PAD_ZERO)
        acc = ct.add(acc, ct.sum(ct.astype(k, ct.float32), axis=0, keepdims=True))
    ct.store(out, index=(t, 0), tile=ct.astype(acc, out.dtype), allow_tma=False)


def _time(fn, iters=50):
    for _ in range(5):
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


def main():
    torch.manual_seed(0)
    S, N, D, TOPK = 8192, 2048, 512, 512
    table = torch.randn(N, D, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(S, D, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.current_stream()

    # Realistic index rows: causal-bounded random picks, -free (all valid) so both
    # kernels move identical volume.
    idx = torch.stack([torch.randperm(N, device="cuda")[:TOPK] for _ in range(64)])
    idx = idx[torch.randint(0, 64, (S,), device="cuda")].int().contiguous()

    vol_gb = S * TOPK * D * 2 / 1e9  # nominal bf16 bytes touched per launch
    print(f"table {N}x{D} bf16 ({N * D * 2 / 1e6:.1f} MB, L2-resident), "
          f"{S} queries x {TOPK} rows -> nominal {vol_gb:.2f} GB/launch")

    for block_n in (64, 128):
        g_us = _time(lambda: ct.launch(stream, (S,), _gather_stream, (table, idx, out, TOPK, D, block_n)))
        d_us = _time(lambda: ct.launch(stream, (S,), _dense_stream, (table, out, TOPK, D, block_n, N // block_n)))
        print(
            f"BLOCK_N={block_n:4d}: gather {g_us:8.1f} us ({vol_gb / (g_us * 1e-6):7.0f} GB/s eff) | "
            f"dense {d_us:8.1f} us ({vol_gb / (d_us * 1e-6):7.0f} GB/s eff) | "
            f"gather/dense {g_us / d_us:.2f}x"
        )


if __name__ == "__main__":
    main()
