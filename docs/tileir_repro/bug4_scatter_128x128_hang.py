"""Bug 4: tileiras hang (>15 min) on a counting-sort scatter kernel at (128, 128).

The kernel below is bastile's MoE routing _scatter_kernel verbatim (one-hot
prefix-sum ranking, deterministic counting-sort placement). At tile shape
(TILE_S=128, TILE_E=128) -- exactly the shape the library picks for 128
experts -- tileiras never returns (killed at 900 s in verification), while
(64, 256) and (8, 2048) compile in ~4 s. Run with no args; the failing case
is stopped by a 120 s compiler watchdog so the script always terminates.
"""
import os, subprocess, sys, time

COMPILER_TIMEOUT = 120
# name: (TILE_S, TILE_E, expected, note)
# (tile_s, tile_e, ids dtype, expected, note). The ONLY difference between
# the failing and first passing case is the id dtype: int32 hangs, int64
# compiles in ~1.4 s at the identical shape. S / grid size are irrelevant
# (int32 hangs at S=16384 and 32768, grids 8 and 148).
CASES = {
    "ts128-te128-i32": (128, 128, "i32", "timeout", "128x128, int32 ids  << BUG (unbounded)"),
    "ts128-te128-i64": (128, 128, "i64", "ok", "128x128, int64 ids (only delta: dtype)"),
    "ts64-te256-i32": (64, 256, "i32", "ok", "64x256, int32 ids"),
}

if len(sys.argv) == 1:  # ---- driver ----
    repro = True
    for name, (ts, te, dt, expected, note) in CASES.items():
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0",
                   CUDA_TILE_COMPILER_TIMEOUT_SEC=str(COMPILER_TIMEOUT))
        try:
            r = subprocess.run([sys.executable, os.path.abspath(__file__), name],
                               env=env, capture_output=True, text=True,
                               timeout=COMPILER_TIMEOUT + 120)
            line = next((l for l in r.stdout.splitlines() if l.startswith("RESULT")), f"no RESULT (rc={r.returncode})")
        except subprocess.TimeoutExpired:
            line = "RESULT hang (subprocess timeout)"
        got = "ok" if " ok " in line + " " else ("timeout" if "Timeout" in line or "hang" in line else "crash")
        ok = got == expected
        repro &= ok
        print(f"[{'as expected' if ok else 'UNEXPECTED'}] {name}: {line}   ({note}; expected {expected})")
    print("VERDICT: bug 4", "REPRODUCED" if repro else "DID NOT fully reproduce",
          "- (128,128) scatter tile exceeds the compile watchdog; neighboring shapes compile in seconds")
    sys.exit(0)

# ---- worker ----
import cuda.tile as ct  # noqa: E402
import torch  # noqa: E402

ConstInt = ct.Constant[int]
PAD_ZERO = ct.PaddingMode.ZERO


@ct.kernel
def _scatter_kernel(ids, block_base, perm, inv_perm, row_src, S: ConstInt, TOP_K: ConstInt,
                    NUM_EXPERTS: ConstInt, TILE_S: ConstInt, TILE_E: ConstInt):
    # verbatim from bastile src/bastile/ops/moe/routing.py
    bid = ct.bid(0)
    nblocks = ct.num_blocks(0)
    ntiles = ct.cdiv(S, TILE_S)
    bins = ct.reshape(ct.arange(TILE_E, dtype=ct.int32), (1, TILE_E))
    row_base = ct.reshape(ct.arange(TILE_S, dtype=ct.int32), (TILE_S, 1))
    cursor = ct.astype(ct.load(block_base, index=(bid, 0), shape=(1, TILE_E), padding_mode=PAD_ZERO), ct.float32)
    per_block = ct.cdiv(ntiles, nblocks)
    t_start = bid * per_block
    for i in range(per_block):
        t = t_start + i
        raw = ct.load(ids, index=(t,), shape=(TILE_S,), padding_mode=PAD_ZERO)
        e = ct.reshape(ct.astype(raw, ct.int32), (TILE_S, 1))
        rows = ct.add(ct.full((TILE_S, 1), t * TILE_S, dtype=ct.int32), row_base)
        in_range = ct.less(rows, ct.full((TILE_S, 1), S, dtype=ct.int32))
        keep = in_range & ct.less(e, ct.full((TILE_S, 1), NUM_EXPERTS, dtype=ct.int32))
        onehot = ct.where(ct.equal(e, bins) & keep, 1.0, 0.0)
        rank_all = ct.sub(ct.cumsum(onehot, axis=0), onehot)
        rank = ct.sum(ct.mul(onehot, rank_all), axis=1, keepdims=True)
        base = ct.sum(ct.mul(onehot, cursor), axis=1, keepdims=True)
        pos = ct.astype(ct.add(base, rank), ct.int32)
        neg = ct.full((TILE_S, 1), -1, dtype=ct.int32)
        flat = ct.where(in_range, ct.reshape(rows, (TILE_S, 1)), neg)
        pos_i = ct.where(keep, ct.reshape(pos, (TILE_S, 1)), neg)
        ct.scatter(perm, (pos_i,), flat, check_bounds=True)
        ct.scatter(inv_perm, (flat,), pos_i, check_bounds=True)
        ct.scatter(row_src, (pos_i,),
                   ct.floordiv(flat, ct.full((TILE_S, 1), TOP_K, dtype=ct.int32)), check_bounds=True)
        cursor = ct.add(cursor, ct.sum(onehot, axis=0, keepdims=True))


def worker(name):
    tile_s, tile_e, dt, _, _ = CASES[name]
    S, top_k, nblocks = 32768, 8, 8
    num_experts = tile_e  # pow2 bin count == histogram width
    dtype = torch.int64 if dt == "i64" else torch.int32
    ids = torch.randint(0, num_experts, (S,), device="cuda", dtype=dtype)
    block_base = torch.zeros(nblocks, tile_e, device="cuda", dtype=torch.int32)
    perm = torch.full((S,), -1, device="cuda", dtype=torch.int32)
    inv_perm = torch.full((S,), -1, device="cuda", dtype=torch.int32)
    row_src = torch.full((S,), -1, device="cuda", dtype=torch.int32)
    t0 = time.time()
    try:
        ct.launch(torch.cuda.current_stream(), (nblocks,), _scatter_kernel,
                  (ids, block_base, perm, inv_perm, row_src, S, top_k, num_experts, tile_s, tile_e))
        torch.cuda.synchronize()
        print(f"RESULT ok {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"RESULT {type(e).__name__} after {time.time() - t0:.1f}s: {(str(e).splitlines() or [''])[0]}")


worker(sys.argv[1])
