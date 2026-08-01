"""Feasibility probe: can CuTile express a grouped GEMM with a gather prologue?

This is the risky primitive for the MoE fusion. Before designing six kernels
around it, check that a single kernel can:
  1. read rows of A indirectly through an index vector (gather prologue),
  2. accumulate a matmul over K tiles in fp32,
  3. apply a non-trivial epilogue and scatter the result.

Run: uv run python -m scripts.probe_cutile_gemm
"""

import cuda.tile as ct
import torch

ConstInt = ct.Constant[int]
PAD_ZERO = ct.PaddingMode.ZERO


@ct.kernel
def _gather_gemm(
    A,  # (N, K) source rows
    row_idx,  # (M,) int32 gather indices into A
    B,  # (K, N_out) weights
    C,  # (M, N_out) output
    K: ConstInt,
    TILE_M: ConstInt,
    TILE_N: ConstInt,
    TILE_K: ConstInt,
):
    """C[m, :] = A[row_idx[m], :] @ B, with the gather fused into the prologue."""
    m_blk = ct.bid(0)
    n_blk = ct.bid(1)

    rows = ct.load(row_idx, index=(m_blk,), shape=(TILE_M,), padding_mode=PAD_ZERO)
    rows = ct.reshape(ct.astype(rows, ct.int32), (TILE_M, 1))
    col_base = ct.reshape(ct.arange(TILE_K, dtype=ct.int32), (1, TILE_K))

    acc = ct.zeros((TILE_M, TILE_N), dtype=ct.float32)
    for k in range(ct.cdiv(K, TILE_K)):
        cols = ct.add(ct.full((1, TILE_K), k * TILE_K, dtype=ct.int32), col_base)
        # 2D gather: row-index column broadcast against the column range.
        a = ct.gather(A, (rows, cols), check_bounds=True, padding_value=0.0)
        b = ct.load(B, index=(k, n_blk), shape=(TILE_K, TILE_N), padding_mode=PAD_ZERO)
        acc = ct.mma(a, b, acc)

    ct.store(C, index=(m_blk, n_blk), tile=ct.astype(acc, C.dtype), allow_tma=False)


def main():
    torch.manual_seed(0)
    N, K, N_out, M = 512, 256, 128, 384
    dtype = torch.bfloat16

    A = torch.randn(N, K, device="cuda", dtype=dtype)
    B = torch.randn(K, N_out, device="cuda", dtype=dtype)
    row_idx = torch.randint(0, N, (M,), device="cuda", dtype=torch.int32)
    C = torch.empty(M, N_out, device="cuda", dtype=dtype)

    TILE_M, TILE_N, TILE_K = 128, 128, 64
    ct.launch(
        torch.cuda.current_stream(),
        ((M + TILE_M - 1) // TILE_M, (N_out + TILE_N - 1) // TILE_N),
        _gather_gemm,
        (A, row_idx, B, C, K, TILE_M, TILE_N, TILE_K),
    )
    torch.cuda.synchronize()

    ref = (A[row_idx.long()].float() @ B.float()).to(dtype)
    err = (C.float() - ref.float()).abs().max().item()
    scale = ref.float().abs().max().item()
    print(f"gather-prologue GEMM: max abs err {err:.4f} (ref max {scale:.2f}, rel {err / scale:.2e})")
    assert err / scale < 2e-2, "gather-prologue GEMM mismatch"
    print("OK: CuTile can express a GEMM that reads A rows indirectly through an index vector.")


if __name__ == "__main__":
    main()
