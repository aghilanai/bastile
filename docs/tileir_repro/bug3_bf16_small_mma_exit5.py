"""Bug 3: hard tileiras codegen crash (exit 5) - bf16 weight tile at mix width 8.

Distilled from bastile _hc_bwd_cols. A kernel that (a) loads a bf16 weight
tile (NMIXP, 256) and upcasts it to fp32, (b) uses its rows in a broadcast-FMA
linear path together with a `c * x` scalar-broadcast term, and (c) also feeds
the same activation tile into a decomposed-bf16 MMA block, makes tileiras exit
with status 5 ("failed to compile Tile IR program") in ~0.3 s -- but only at
NMIXP=8. Changing ONLY NMIXP to 32, or ONLY the weight dtype to fp32, makes it
compile fine. All three of (a)+(b)+(c) are required: dropping the c*x term,
the linear path, or the MMA block each makes NMIXP=8/bf16 compile.
Run with no args.
"""
import os, subprocess, sys, time

COMPILER_TIMEOUT = 60
# name: (nmixp, fn_dtype, expected, note)
CASES = {
    "bf16-nmixp8": (8, "bf16", "crash", "bf16 weights, mix width 8  << BUG (exit 5)"),
    "fp32-nmixp8": (8, "fp32", "ok", "only dtype changed to fp32"),
    "bf16-nmixp32": (32, "bf16", "ok", "only NMIXP changed to 32"),
}

if len(sys.argv) == 1:  # ---- driver ----
    repro = True
    for name, (nmixp, dt, expected, note) in CASES.items():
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
    print("VERDICT: bug 3", "REPRODUCED" if repro else "DID NOT fully reproduce",
          "- tileiras exit 5 for the bf16 weight tile at mix width 8; fp32 or width 32 compile")
    sys.exit(0)

# ---- worker ----
import cuda.tile as ct  # noqa: E402
import torch  # noqa: E402

ConstInt = ct.Constant[int]
PAD_ZERO = ct.PaddingMode.ZERO


@ct.kernel(occupancy=1)
def _cols(X, FN, A, MISC, DX, DFNP, TILE_M: ConstInt, TILE_K: ConstInt,
          NMIX: ConstInt, NMIXP: ConstInt):
    kc = ct.bid(0)
    sp = ct.bid(1)
    ns = ct.num_blocks(1)
    upper = (X.shape[0] + TILE_M - 1) // TILE_M
    # (a) weight tile loaded in its storage dtype (bf16 in the failing case)
    fnc = ct.astype(ct.load(FN, index=(0, kc), shape=(NMIXP, TILE_K), padding_mode=PAD_ZERO), ct.float32)
    dfn = ct.zeros((NMIXP, TILE_K), dtype=ct.float32)
    for i in range(sp, upper, ns):
        xf = ct.astype(ct.load(X, index=(i, kc), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO), ct.float32)
        at = ct.load(A, index=(i, 0), shape=(TILE_M, NMIXP), padding_mode=PAD_ZERO)
        c = ct.extract(ct.load(MISC, index=(i, 0), shape=(TILE_M, 8), padding_mode=PAD_ZERO), (0, 0), (TILE_M, 1))
        # (b) scalar-broadcast term + broadcast-FMA linear path over the weight rows
        dx = c * xf
        for j in range(NMIX):
            dx = dx + ct.extract(at, (0, j), (TILE_M, 1)) * ct.extract(fnc, (j, 0), (1, TILE_K))
        ct.store(DX, index=(i, kc), tile=ct.astype(dx, DX.dtype), allow_tma=False)
        # (c) decomposed-bf16 MMA block reusing the same activation tile
        atT = ct.transpose(at)
        ah = ct.astype(atT, ct.bfloat16)
        a1 = atT - ct.astype(ah, ct.float32)
        am = ct.astype(a1, ct.bfloat16)
        al = ct.astype(a1 - ct.astype(am, ct.float32), ct.bfloat16)
        part = ct.zeros((NMIXP, TILE_K), dtype=ct.float32)
        xh = ct.astype(xf, ct.bfloat16)
        part = ct.mma(ah, xh, part)
        part = ct.mma(am, xh, part)
        part = ct.mma(al, xh, part)
        dfn = dfn + part
    ct.store(DFNP, index=(sp, 0, kc), tile=ct.reshape(dfn, (1, NMIXP, TILE_K)), allow_tma=False)


def worker(name):
    nmixp, dt, _, _ = CASES[name]
    fn_dtype = torch.bfloat16 if dt == "bf16" else torch.float32
    H, D, M, NMIX = 2, 512, 64, 8  # hc_mult=2 geometry: (2+H)*H = 8 mix rows
    tile_m, tile_k, splits = 16, 256, 2
    nch = H * D // tile_k
    X = torch.randn(M, H * D, device="cuda", dtype=torch.bfloat16)
    FN = torch.randn(NMIX, H * D, device="cuda", dtype=fn_dtype)
    A = torch.randn(M, nmixp, device="cuda", dtype=torch.float32)
    MISC = torch.randn(M, 8, device="cuda", dtype=torch.float32)
    DX = torch.empty(M, H * D, device="cuda", dtype=torch.bfloat16)
    DFNP = torch.empty(splits, nmixp, H * D, device="cuda", dtype=torch.float32)
    t0 = time.time()
    try:
        ct.launch(torch.cuda.current_stream(), (nch, splits), _cols,
                  (X, FN, A, MISC, DX, DFNP, tile_m, tile_k, NMIX, nmixp))
        torch.cuda.synchronize()
        print(f"RESULT ok {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"RESULT {type(e).__name__} after {time.time() - t0:.1f}s: {(str(e).splitlines() or [''])[0]}")


worker(sys.argv[1])
