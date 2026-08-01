"""Bug 1: tileiras SIGSEGV, compile time scaling with gathered-tile rows.

A (BLOCK_G, 512) tile produced by ct.gather, whose f32 MMA result goes through
a masked select `ct.where(valid, s, -inf)` (flash-attention masking), crashes
or blows up tileiras as a function of BLOCK_G. Controls show the select on the
gathered tile's MMA result is the trigger: the identical kernel with dense
loads, or with the gather but without the select, compiles in seconds.
Run with no args; each case runs in a fresh subprocess (cold compile).
"""
import os, subprocess, sys, time

COMPILER_TIMEOUT = 300  # tileiras watchdog inside the worker (seconds)
# name: (BLOCK_G, dense, mask, expected, note)
CASES = {
    "rows32": (32, 0, 1, "ok", "gather+mask+chain, 32-row tile"),
    "rows64": (64, 0, 1, "ok", "gather+mask+chain, 64-row tile"),
    "rows128": (128, 0, 1, "crash", "gather+mask+chain, 128-row tile  << BUG"),
    "rows128-dense": (128, 1, 1, "ok", "control: dense load instead of gather"),
    "rows128-nomask": (128, 0, 0, "ok", "control: gather+chain, no -inf select"),
}

if len(sys.argv) == 1:  # ---- driver ----
    repro = True
    for name, (bg, dense, mask, expected, note) in CASES.items():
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
    print("VERDICT: bug 1", "REPRODUCED" if repro else "DID NOT fully reproduce",
          "- gathered 128-row tile + masked select crashes tileiras; controls compile")
    sys.exit(0)

# ---- worker: compile one variant ----
import cuda.tile as ct  # noqa: E402
import torch  # noqa: E402

ConstInt = ct.Constant[int]
PAD_ZERO = ct.PaddingMode.ZERO
NEG_INF = float("-inf")


@ct.kernel
def _gather_softmax(q, comp, topk_idx, o, TOPK: ConstInt, H: ConstInt, D: ConstInt,
                    BLOCK_G: ConstInt, DENSE: ConstInt, MASK: ConstInt):
    # distilled from bastile _csa_fwd segment 2 (online softmax over gathered K)
    t = ct.bid(0)
    qt = ct.reshape(ct.load(q, index=(t, 0, 0), shape=(1, H, D), padding_mode=PAD_ZERO), (H, D))
    m_i = ct.full((H,), NEG_INF, dtype=ct.float32)
    l_i = ct.zeros((H,), dtype=ct.float32)
    acc = ct.zeros((H, D), dtype=ct.float32)
    scale = ct.full((H, 1), 0.1275, dtype=ct.float32)
    all_idx = ct.reshape(ct.load(topk_idx, index=(t, 0), shape=(1, TOPK), padding_mode=PAD_ZERO), (TOPK,))
    nvalid = ct.sum(ct.where(ct.greater_equal(all_idx, ct.zeros((TOPK,), dtype=ct.int32)), 1, 0), axis=0)
    nblocks = (nvalid.item() + BLOCK_G - 1) // BLOCK_G
    col = ct.reshape(ct.arange(D, dtype=ct.int32), (1, D))
    for g in range(nblocks):
        rows = ct.reshape(ct.load(topk_idx, index=(t, g), shape=(1, BLOCK_G), padding_mode=PAD_ZERO), (BLOCK_G,))
        valid = ct.greater_equal(rows, ct.zeros((BLOCK_G,), dtype=ct.int32))
        safe = ct.where(valid, rows, ct.zeros((BLOCK_G,), dtype=ct.int32))
        if DENSE == 1:
            k = ct.reshape(ct.load(comp, index=(g, 0), shape=(BLOCK_G, D), padding_mode=PAD_ZERO), (BLOCK_G, D))
        else:
            k = ct.gather(comp, (ct.reshape(safe, (BLOCK_G, 1)), col), check_bounds=True, padding_value=0.0)
        s = ct.mma(qt, ct.transpose(k), ct.zeros((H, BLOCK_G), dtype=ct.float32))
        s = ct.mul(s, scale)
        if MASK == 1:  # the trigger: masked select on the gathered tile's MMA result
            s = ct.where(ct.broadcast_to(ct.reshape(valid, (1, BLOCK_G)), (H, BLOCK_G)), s,
                         ct.full((H, BLOCK_G), NEG_INF, dtype=ct.float32))
        m_new = ct.maximum(m_i, ct.max(s, axis=1))
        m_safe = ct.where(ct.equal(m_new, ct.full((H,), NEG_INF, dtype=ct.float32)),
                          ct.zeros((H,), dtype=ct.float32), m_new)
        alpha = ct.exp2(ct.sub(m_i, m_safe), flush_to_zero=True)
        p = ct.exp2(ct.sub(s, ct.reshape(m_safe, (H, 1))), flush_to_zero=True)
        l_i = ct.add(ct.mul(l_i, alpha), ct.sum(p, axis=1))
        acc = ct.mul(acc, ct.reshape(alpha, (H, 1)))
        acc = ct.mma(ct.astype(p, ct.bfloat16), k, acc)
        m_i = m_new
    out = ct.mul(acc, ct.truediv(ct.full((H, 1), 1.0, dtype=ct.float32), ct.reshape(l_i, (H, 1)),
                                 rounding_mode=ct.RoundingMode.APPROX, flush_to_zero=True))
    ct.store(o, index=(t, 0, 0), tile=ct.reshape(ct.astype(out, o.dtype), (1, H, D)), allow_tma=False)


def worker(name):
    bg, dense, mask, _, _ = CASES[name]
    H = int(os.environ.get("H", "16"))  # H=64 (production) also crashes at bg=32, ~7 min
    D, TOPK, T_c, S = 512, 512, 2048, 8
    q = torch.randn(S, H, D, device="cuda", dtype=torch.bfloat16)
    comp = torch.randn(T_c, D, device="cuda", dtype=torch.bfloat16)
    idx = torch.randint(0, T_c, (S, TOPK), device="cuda", dtype=torch.int32)
    o = torch.empty(S, H, D, device="cuda", dtype=torch.bfloat16)
    t0 = time.time()
    try:
        ct.launch(torch.cuda.current_stream(), (S,), _gather_softmax,
                  (q, comp, idx, o, TOPK, H, D, bg, dense, mask))
        torch.cuda.synchronize()
        print(f"RESULT ok {time.time() - t0:.1f}s")
    except Exception as e:
        first = (str(e).splitlines() or [""])[0]
        print(f"RESULT {type(e).__name__} after {time.time() - t0:.1f}s: {first}")


worker(sys.argv[1])
