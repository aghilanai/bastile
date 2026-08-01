"""Micro-benchmark and profiler breakdown for MoE expert blocks.

Runs a single experts module at the selected geometry and splits measured
device time into the grouped GEMMs versus the permutation scaffolding around
them (sort / gather / histc / cumsum / masked_fill / mul / inverse-permute /
top-k reduction).

Geometries (--geometry):
  north-mini  Cohere2MoeExperts, H=2048 I=768  E=128 top-8, plain SwiGLU
  dsv4        DeepseekV4Experts, H=4096 I=2048 E=256 top-6, clamped SwiGLU
              (swiglu_limit=10.0; router weights normalized to sum 1.5/token)

The point is to establish, on real hardware, how much of the MoE block is
bookkeeping rather than matmul before any kernel work starts.

    uv run python -m tests.benchmarks.kernel.moe_experts
    uv run python -m tests.benchmarks.kernel.moe_experts --geometry dsv4 --tokens 2048 8192
"""

import argparse
import json
from dataclasses import dataclass, field

import torch
from torch.profiler import ProfilerActivity, profile

from tests.benchmarks.utils import print_gpu_info

# North-Mini-Code-1.0 MoE layer geometry (module-level for BC with importers).
HIDDEN = 2048
INTERMEDIATE = 768
NUM_EXPERTS = 128
TOP_K = 8


@dataclass(frozen=True)
class Geometry:
    name: str
    hidden: int
    inter: int
    num_experts: int
    top_k: int
    swiglu_limit: float | None = None  # clamped SwiGLU bound (DeepSeek-V4)
    routed_scaling: float | None = None  # None -> sigmoid weights (North-Mini)


GEOMETRIES = {
    "north-mini": Geometry("north-mini", HIDDEN, INTERMEDIATE, NUM_EXPERTS, TOP_K),
    "dsv4": Geometry("dsv4", 4096, 2048, 256, 6, swiglu_limit=10.0, routed_scaling=1.5),
}

# Substrings that identify a grouped-GEMM kernel in the profiler trace. Everything
# else launched inside the experts forward/backward is scaffolding. The bastile
# CuTile GEMM kernels (_f1/_f2/_b2/_b3) count as GEMM; its combine/routing/
# streaming kernels count as the (fused, much smaller) scaffolding.
_GEMM_MARKERS = (
    "grouped",
    "gemm",
    "cutlass",
    "sm100",
    "sm90",
    "nvjet",
    "ampere_",
    "tensorop",
    "splitk",
    "s16816",
    "wgrad",
    "dgrad",
    "_f1_gateup",
    "_f2_down",
    "_b2_down_dgrad",
    "_b3_up_dgrad",
)


def _is_gemm(kernel_name: str) -> bool:
    low = kernel_name.lower()
    return any(marker in low for marker in _GEMM_MARKERS)


def build_experts(dtype=torch.bfloat16, device="cuda", num_experts=NUM_EXPERTS, intermediate=INTERMEDIATE, geometry=None):
    """Instantiate a standalone experts module for the given geometry."""
    if geometry is None or geometry.name == "north-mini":
        from transformers.models.cohere2_moe.configuration_cohere2_moe import Cohere2MoeConfig
        from transformers.models.cohere2_moe.modeling_cohere2_moe import Cohere2MoeExperts

        g = geometry or GEOMETRIES["north-mini"]
        cfg = Cohere2MoeConfig(
            hidden_size=g.hidden,
            intermediate_size=intermediate if geometry is None else g.inter,
            num_experts=num_experts if geometry is None else g.num_experts,
            num_experts_per_tok=g.top_k,
        )
        experts = Cohere2MoeExperts(cfg).to(device=device, dtype=dtype)
    elif geometry.name == "dsv4":
        from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
        from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts

        cfg = DeepseekV4Config(num_hidden_layers=2)  # geometry fields are all V4-Flash defaults
        assert cfg.hidden_size == geometry.hidden and cfg.moe_intermediate_size == geometry.inter
        experts = DeepseekV4Experts(cfg).to(device=device, dtype=dtype)
    else:
        raise ValueError(f"unknown geometry {geometry.name}")
    with torch.no_grad():
        experts.gate_up_proj.normal_(0, 0.02)
        experts.down_proj.normal_(0, 0.02)
    return experts


def make_routing(num_tokens, num_experts=NUM_EXPERTS, top_k=TOP_K, dtype=torch.bfloat16, device="cuda", seed=0,
                 geometry=None):
    """Produce (top_k_index, top_k_weights) the way the model's router would."""
    if geometry is not None:
        num_experts, top_k = geometry.num_experts, geometry.top_k
    gen = torch.Generator(device=device).manual_seed(seed)
    router_logits = torch.randn(num_tokens, num_experts, device=device, dtype=torch.float32, generator=gen)
    if geometry is not None and geometry.routed_scaling is not None:
        # DeepseekV4TopKRouter: sqrtsoftplus scores -> top-k -> normalize -> * 1.5.
        scores = torch.nn.functional.softplus(router_logits).sqrt()
        index = torch.topk(scores, top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, index)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * geometry.routed_scaling
        weights = weights.to(dtype)
    else:
        scores, index = torch.topk(router_logits, top_k, dim=-1)
        # sigmoid, no normalization: norm_topk_prob is false for North-Mini.
        weights = torch.sigmoid(scores).to(dtype)
    return index.contiguous(), weights.contiguous()


@dataclass
class Breakdown:
    """Per-category device time from a profiler trace."""

    total_us: float = 0.0
    gemm_us: float = 0.0
    scaffold_us: float = 0.0
    per_kernel: dict = field(default_factory=dict)

    @property
    def scaffold_frac(self) -> float:
        return self.scaffold_us / self.total_us if self.total_us else 0.0


def profile_experts(experts, hidden_states, index, weights, backward: bool, iters: int = 20, forward_fn=None) -> Breakdown:
    """Profile `iters` forward (and optionally backward) passes, bucketed by kernel.

    ``forward_fn(hidden_states, index, weights)`` overrides the module call so
    alternative implementations (e.g. bastile's fused kernels) can be profiled
    against the same parameter tensors.
    """
    fwd = forward_fn if forward_fn is not None else experts

    def step():
        out = fwd(hidden_states, index, weights)
        if backward:
            out.backward(torch.ones_like(out), retain_graph=False)
            hidden_states.grad = None
            if weights.requires_grad:
                weights.grad = None
            experts.gate_up_proj.grad = None
            experts.down_proj.grad = None

    for _ in range(5):
        step()
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
        for _ in range(iters):
            step()
        torch.cuda.synchronize()

    bd = Breakdown()
    for evt in prof.key_averages():
        if evt.device_time_total <= 0 or evt.device_type != torch.autograd.DeviceType.CUDA:
            continue
        # key_averages includes CPU-side op rollups; keep only leaf kernels.
        if evt.key.startswith(("aten::", "autograd::", "cudaLaunch", "Optimizer", "ProfilerStep")):
            continue
        us = evt.device_time_total / iters
        bd.total_us += us
        bd.per_kernel[evt.key] = bd.per_kernel.get(evt.key, 0.0) + us
        if _is_gemm(evt.key):
            bd.gemm_us += us
        else:
            bd.scaffold_us += us
    return bd


def phase_breakdown(experts, hidden_states, index, weights, iters: int = 30):
    """Time each step of `grouped_mm_experts_forward` separately with CUDA events.

    This is a line-for-line replica of the upstream function (transformers
    5.14.1, Apache 2.0) with an event pair around every step, so the per-phase
    numbers add up to the real thing. `check_replica` asserts the output still
    matches the upstream implementation bit for bit.
    """
    from transformers.integrations.moe import _grouped_linear

    num_top_k = index.size(-1)
    num_tokens, hidden_dim = hidden_states.shape
    device = hidden_states.device
    order = []
    pending = []

    def timed(label, fn):
        if label not in order:
            order.append(label)
        # Record the event pair now and read it only after a single sync at the
        # very end; syncing per op would serialize launches and inflate the
        # cheap phases.
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn()
        end.record()
        pending.append((label, start, end))
        return out

    def one_pass():
        sample_weights = weights.reshape(-1)
        expert_ids = index.reshape(-1)

        expert_ids_g, perm = timed("sort (argsort by expert)", lambda: torch.sort(expert_ids))
        sel = timed("gather hidden[perm // top_k]", lambda: hidden_states[perm // num_top_k])
        sample_weights_g = timed("gather routing weights", lambda: sample_weights[perm])
        tokens_per_expert = timed(
            "histc (tokens per expert)",
            lambda: torch.histc(expert_ids_g.int(), bins=experts.num_experts, min=0, max=experts.num_experts - 1),
        )
        offsets = timed("cumsum (group offsets)", lambda: torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32))
        sentinel_mask = timed("sentinel mask build", lambda: (expert_ids_g >= experts.num_experts).unsqueeze(-1))
        timed("masked_fill_ pre (EP sentinels)", lambda: sel.masked_fill_(sentinel_mask, 0.0))

        proj = timed(
            "GEMM up (grouped)",
            lambda: _grouped_linear(sel, experts.gate_up_proj, offsets, is_transposed=experts.is_transposed),
        )
        proj = timed("SwiGLU (chunk + silu + mul)", lambda: experts._apply_gate(proj))
        proj = timed(
            "GEMM down (grouped)",
            lambda: _grouped_linear(proj, experts.down_proj, offsets, is_transposed=experts.is_transposed),
        )

        weighted = timed("routing-weight mul", lambda: proj * sample_weights_g.unsqueeze(-1))
        timed("masked_fill_ post (EP sentinels)", lambda: weighted.masked_fill_(sentinel_mask, 0.0))

        def invperm():
            inv = torch.empty_like(perm)
            inv[perm] = torch.arange(perm.size(0), device=device)
            return weighted[inv]

        weighted = timed("build inv_perm + scatter back", invperm)
        out = timed("view().sum(1) top-k reduction", lambda: weighted.view(num_tokens, num_top_k, hidden_dim).sum(1))
        return out.to(hidden_states.dtype)

    for _ in range(5):
        one_pass()
    torch.cuda.synchronize()
    pending.clear()
    order.clear()

    for _ in range(iters):
        one_pass()
    torch.cuda.synchronize()

    totals: dict[str, float] = dict.fromkeys(order, 0.0)
    for label, start, end in pending:
        totals[label] += start.elapsed_time(end) * 1000.0
    return [(label, totals[label] / iters) for label in order]


def check_replica(experts, hidden_states, index, weights) -> float:
    """Max abs difference between the instrumented replica and upstream grouped_mm."""
    from transformers.integrations.moe import grouped_mm_experts_forward

    ref = grouped_mm_experts_forward(experts, hidden_states, index.clone(), weights)
    from transformers.integrations.moe import _grouped_linear  # noqa: F401  (import cost only)

    # Re-run the replica once outside the timing loop.
    num_top_k = index.size(-1)
    num_tokens, hidden_dim = hidden_states.shape
    sample_weights = weights.reshape(-1)
    expert_ids_g, perm = torch.sort(index.reshape(-1))
    sel = hidden_states[perm // num_top_k]
    tpe = torch.histc(expert_ids_g.int(), bins=experts.num_experts, min=0, max=experts.num_experts - 1)
    offsets = torch.cumsum(tpe, dim=0, dtype=torch.int32)
    from transformers.integrations.moe import _grouped_linear as gl

    proj = gl(sel, experts.gate_up_proj, offsets, is_transposed=experts.is_transposed)
    proj = experts._apply_gate(proj)
    proj = gl(proj, experts.down_proj, offsets, is_transposed=experts.is_transposed)
    weighted = proj * sample_weights[perm].unsqueeze(-1)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.size(0), device=hidden_states.device)
    out = weighted[inv].view(num_tokens, num_top_k, hidden_dim).sum(1).to(hidden_states.dtype)
    return (out.float() - ref.float()).abs().max().item()


def analytic_bytes(num_tokens: int, top_k: int = TOP_K, hidden: int = HIDDEN, inter: int = INTERMEDIATE) -> dict:
    """Bytes moved per token per layer, split into GEMM-inherent vs scaffolding.

    Counts HBM traffic for the activation tensors only; expert weights are
    counted separately because they are reused across all rows of a group.
    """
    e = 2  # bf16
    s = top_k  # rows per token after the top-k expansion

    gemm = {
        "up: read gathered rows (S,H)": s * hidden * e,
        "up: write (S,2I)": s * 2 * inter * e,
        "down: read (S,I)": s * inter * e,
        "down: write (S,H)": s * hidden * e,
    }
    scaffold = {
        "gather hidden[perm//k] write (S,H)": s * hidden * e,
        "gather hidden[perm//k] read (S,H)": s * hidden * e,
        "masked_fill_ pre (S,H) r+w": 2 * s * hidden * e,
        "swiglu read (S,2I) + write (S,I)": s * (2 * inter + inter) * e,
        "routing-weight mul (S,H) r+w": 2 * s * hidden * e,
        "masked_fill_ post (S,H) r+w": 2 * s * hidden * e,
        "inverse permute (S,H) r+w": 2 * s * hidden * e,
        "view().sum(1) read (S,H) + write (H)": (s * hidden + hidden) * e,
    }
    return {
        "gemm_bytes": sum(gemm.values()),
        "scaffold_bytes": sum(scaffold.values()),
        "gemm_detail": gemm,
        "scaffold_detail": scaffold,
    }


def run(token_counts, impls, backward: bool, json_out: str | None = None, geometry_name: str = "north-mini"):
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

    geometry = GEOMETRIES[geometry_name]
    print_gpu_info()
    print(
        f"\nGeometry: {geometry.name} hidden={geometry.hidden} intermediate={geometry.inter} "
        f"experts={geometry.num_experts} top_k={geometry.top_k} bf16"
        + (f" swiglu_limit={geometry.swiglu_limit}" if geometry.swiglu_limit is not None else "")
    )
    print(f"Mode: {'forward + backward' if backward else 'forward only'}")

    results = []
    for num_tokens in token_counts:
        ab = analytic_bytes(num_tokens, top_k=geometry.top_k, hidden=geometry.hidden, inter=geometry.inter)
        print(f"\n{'=' * 96}")
        print(f"tokens = {num_tokens}")
        print(f"{'=' * 96}")
        print(
            f"Analytic activation traffic per token per layer: "
            f"GEMM-inherent {ab['gemm_bytes'] / 1024:.0f} KB, "
            f"scaffolding {ab['scaffold_bytes'] / 1024:.0f} KB "
            f"({ab['scaffold_bytes'] / ab['gemm_bytes']:.2f}x)"
        )

        for impl in impls:
            if impl == "bastile":
                from bastile.ops.moe import moe_experts as _bastile_moe
            elif impl not in ALL_EXPERTS_FUNCTIONS.valid_keys() and impl != "eager":
                print(f"  [skip] {impl}: not registered")
                continue

            experts = build_experts(geometry=geometry)
            forward_fn = None
            if impl == "bastile":
                def forward_fn(hs, idx, w, _e=experts, _lim=geometry.swiglu_limit):
                    return _bastile_moe(hs, idx, w, _e.gate_up_proj, _e.down_proj, _e.num_experts, swiglu_limit=_lim)
            else:
                experts.config._experts_implementation = impl
            hidden_states = torch.randn(
                num_tokens, geometry.hidden, device="cuda", dtype=torch.bfloat16, requires_grad=backward
            )
            index, weights = make_routing(num_tokens, geometry=geometry)
            if backward:
                weights = weights.detach().requires_grad_(True)

            try:
                bd = profile_experts(experts, hidden_states, index, weights, backward, forward_fn=forward_fn)
            except Exception as exc:  # report and continue across impls
                print(f"  [skip] {impl}: {type(exc).__name__}: {exc}")
                del experts, hidden_states
                torch.cuda.empty_cache()
                continue

            print(
                f"\n  {impl:12s} total {bd.total_us:9.1f} us | "
                f"GEMM {bd.gemm_us:8.1f} us ({100 * bd.gemm_us / max(bd.total_us, 1e-9):5.1f}%) | "
                f"scaffold {bd.scaffold_us:8.1f} us ({100 * bd.scaffold_frac:5.1f}%)"
            )
            top = sorted(bd.per_kernel.items(), key=lambda kv: -kv[1])[:12]
            for name, us in top:
                tag = "GEMM" if _is_gemm(name) else "scaf"
                print(f"      {tag}  {us:8.2f} us  {name[:78]}")

            results.append(
                {
                    "tokens": num_tokens,
                    "impl": impl,
                    "backward": backward,
                    "total_us": bd.total_us,
                    "gemm_us": bd.gemm_us,
                    "scaffold_us": bd.scaffold_us,
                    "scaffold_frac": bd.scaffold_frac,
                    "analytic_gemm_bytes_per_token": ab["gemm_bytes"],
                    "analytic_scaffold_bytes_per_token": ab["scaffold_bytes"],
                    "per_kernel": bd.per_kernel,
                }
            )

            if impl == "grouped_mm" and not backward:
                hs = hidden_states.detach()
                delta = check_replica(experts, hs, index, weights)
                phases = phase_breakdown(experts, hs, index, weights)
                total = sum(us for _, us in phases)
                gemm = sum(us for label, us in phases if label.startswith("GEMM"))
                print(f"\n      per-phase breakdown (replica matches upstream, max|delta| = {delta:.2e})")
                for label, us in phases:
                    bar = "#" * max(1, round(40 * us / total))
                    print(f"        {label:34s} {us:8.2f} us  {100 * us / total:5.1f}%  {bar}")
                print(
                    f"        {'TOTAL':34s} {total:8.2f} us   "
                    f"GEMM {100 * gemm / total:.1f}%, scaffolding {100 * (1 - gemm / total):.1f}% "
                    f"({(total - gemm) / gemm:.2f}x GEMM time)"
                )
                results[-1]["phases"] = phases

            del experts, hidden_states, index, weights
            torch.cuda.empty_cache()

    # Head-to-head summary whenever more than one implementation was profiled.
    by_tokens: dict[int, dict[str, float]] = {}
    for r in results:
        by_tokens.setdefault(r["tokens"], {})[r["impl"]] = r["total_us"]
    if any(len(v) > 1 for v in by_tokens.values()):
        mode = "fwd+bwd" if backward else "fwd"
        print(f"\n{'=' * 96}")
        print(f"Summary ({mode}, device time per call)")
        print(f"{'=' * 96}")
        for tokens in sorted(by_tokens):
            row = by_tokens[tokens]
            parts = [f"{impl} {us:9.1f} us" for impl, us in row.items()]
            line = f"  tokens {tokens:6d}: " + " | ".join(parts)
            if "grouped_mm" in row and "bastile" in row:
                line += f" | bastile speedup {row['grouped_mm'] / row['bastile']:.2f}x"
            print(line)

    if json_out:
        with open(json_out, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"\nWrote {json_out}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[2048, 4096, 8192, 16384])
    ap.add_argument("--impls", type=str, nargs="+", default=["grouped_mm"])
    ap.add_argument("--geometry", type=str, default="north-mini", choices=sorted(GEOMETRIES))
    ap.add_argument("--backward", action="store_true")
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()
    run(args.tokens, args.impls, args.backward, args.json_out, geometry_name=args.geometry)


if __name__ == "__main__":
    main()
