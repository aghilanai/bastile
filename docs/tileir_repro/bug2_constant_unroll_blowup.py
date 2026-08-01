"""Bug 2: compile-time blowup from ct.Constant trip counts (full unroll).

One kernel body (distilled from bastile _hc_fwd: chunked sum-of-squares +
decomposed-bf16-MMA mix sweep, then a second collapse sweep over the same
input), compiled with ct.Constant[int] chunk counts (fully unrolled) vs plain
runtime scalars (rolled). At NCH=8/NMIXP=8 the unrolled variant never
finishes (>900 s, killed) while the rolled twin compiles in ~3 s; a rolled
NMIXP=32 fused variant also blows up (the report's "combination" bullet).
NOTE: the `latency=` load/store hints (as in the production kernel) are
required — without them the unrolled body compiles ~16 s. Run with no args.
"""
import os, subprocess, sys, time

COMPILER_TIMEOUT = 120
# name: (const_trip, NCH, NMIXP, sweep2, expected, note)
CASES = {
    "const-fused-nch8": (1, 8, 8, 1, "timeout", "ct.Constant trips, unrolled  << BUG"),
    "runtime-fused-nch8": (0, 8, 8, 1, "ok", "same body, runtime trip counts"),
    "const-mixonly-nch64": (1, 64, 32, 0, "ok", "control: unrolled mix sweep alone is fine"),
    "runtime-fused-nmixp32": (0, 32, 32, 1, "timeout", "rolled, NMIXP=32 + 2nd sweep  << also pathological"),
}

if len(sys.argv) == 1:  # ---- driver ----
    repro = True
    for name, (cst, nch, nmixp, sw2, expected, note) in CASES.items():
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
    print("VERDICT: bug 2", "REPRODUCED" if repro else "DID NOT fully reproduce",
          "- ct.Constant trip counts push tileiras past the timeout; runtime scalars compile in seconds")
    sys.exit(0)

# ---- worker ----
import torch, cuda.tile as ct  # noqa: E402,E401

ConstInt, PAD_ZERO = ct.Constant[int], ct.PaddingMode.ZERO


@ct.function
def _body(X, FN, MIX, RSTD, COL, NCH, NCD, TILE_M: ConstInt, TILE_K: ConstInt,
          H: ConstInt, NMIXP: ConstInt, SWEEP2: ConstInt):
    bid = ct.bid(0)
    nb = ct.num_blocks(0)
    upper = (X.shape[0] + TILE_M - 1) // TILE_M
    for i in range(bid, upper, nb):
        ssq = ct.zeros((TILE_M, 1), dtype=ct.float32)
        acc = ct.zeros((TILE_M, NMIXP), dtype=ct.float32)
        for kc in range(NCH):  # ConstInt NCH => fully unrolled
            xf = ct.astype(ct.load(X, index=(i, kc), shape=(TILE_M, TILE_K), padding_mode=PAD_ZERO, latency=10), ct.float32)
            ssq = ssq + ct.sum(xf * xf, axis=1, keepdims=True)
            ftf = ct.astype(ct.load(FN, index=(kc, 0), shape=(TILE_K, NMIXP), order=(1, 0),
                                    padding_mode=PAD_ZERO, latency=4), ct.float32)
            fh = ct.astype(ftf, ct.bfloat16)
            f1 = ftf - ct.astype(fh, ct.float32)
            fm, fl = ct.astype(f1, ct.bfloat16), ct.astype(f1 - ct.astype(ct.astype(f1, ct.bfloat16), ct.float32), ct.bfloat16)
            xh = ct.astype(xf, ct.bfloat16)
            x1 = xf - ct.astype(xh, ct.float32)
            xm, xl = ct.astype(x1, ct.bfloat16), ct.astype(x1 - ct.astype(ct.astype(x1, ct.bfloat16), ct.float32), ct.bfloat16)
            part = ct.zeros((TILE_M, NMIXP), dtype=ct.float32)
            part = ct.mma(xh, fh, part)
            part = ct.mma(xh, fm, part)
            part = ct.mma(xh, fl, part)
            part = ct.mma(xm, fh, part)
            part = ct.mma(xm, fm, part)
            part = ct.mma(xl, fh, part)
            acc = acc + part
        r = ct.rsqrt(ssq * 0.001 + 1e-6)
        ct.store(RSTD, index=(i,), tile=ct.reshape(r, (TILE_M,)), allow_tma=False)
        accr = acc * r
        ct.store(MIX, index=(i, 0), tile=accr, allow_tma=False)
        if SWEEP2 == 1:  # second (collapse) sweep over the same input
            pre = ct.extract(accr, (0, 0), (TILE_M, H))
            for kd in range(NCD):
                colacc = ct.zeros((TILE_M, TILE_K), dtype=ct.float32)
                for hh in range(H):
                    x2 = ct.astype(ct.load(X, index=(i, hh * NCD + kd), shape=(TILE_M, TILE_K),
                                           padding_mode=PAD_ZERO, latency=10), ct.float32)
                    colacc = colacc + ct.extract(pre, (0, hh), (TILE_M, 1)) * x2
                ct.store(COL, index=(i, kd), tile=ct.astype(colacc, COL.dtype), allow_tma=False, latency=3)


@ct.kernel(occupancy=1)
def _mix_const(X, FN, MIX, RSTD, COL, NCH: ConstInt, NCD: ConstInt, TILE_M: ConstInt,
               TILE_K: ConstInt, H: ConstInt, NMIXP: ConstInt, SWEEP2: ConstInt):
    _body(X, FN, MIX, RSTD, COL, NCH, NCD, TILE_M, TILE_K, H, NMIXP, SWEEP2)


@ct.kernel(occupancy=1)
def _mix_runtime(X, FN, MIX, RSTD, COL, NCH, NCD, TILE_M: ConstInt,
                 TILE_K: ConstInt, H: ConstInt, NMIXP: ConstInt, SWEEP2: ConstInt):
    _body(X, FN, MIX, RSTD, COL, NCH, NCD, TILE_M, TILE_K, H, NMIXP, SWEEP2)


def worker(name):
    cst, nch, nmixp, sw2, _, _ = CASES[name]
    TILE_M, TILE_K, H, M = 16, 256, 4, 64
    HD = nch * TILE_K
    X, FN = torch.randn(M, HD, device="cuda"), torch.randn(nmixp, HD, device="cuda")
    MIX, RSTD = torch.empty(M, nmixp, device="cuda"), torch.empty(M, device="cuda")
    COL = torch.empty(M, HD // H, device="cuda")
    args = (X, FN, MIX, RSTD, COL, nch, HD // H // TILE_K, TILE_M, TILE_K, H, nmixp, sw2)
    t0 = time.time()
    try:
        ct.launch(torch.cuda.current_stream(), (4,), _mix_const if cst else _mix_runtime, args)
        torch.cuda.synchronize()
        print(f"RESULT ok {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"RESULT {type(e).__name__} after {time.time() - t0:.1f}s: {(str(e).splitlines() or [''])[0]}")


worker(sys.argv[1])
