"""Unit tests for the CuTile MoE routing index builder (counting sort)."""

import torch


def _reference(top_k_index, num_experts):
    """What transformers.integrations.moe does: argsort + histc + cumsum + inv_perm."""
    ids = top_k_index.reshape(-1)
    expert_ids_g, perm = torch.sort(ids, stable=True)
    tokens_per_expert = torch.histc(expert_ids_g.int(), bins=num_experts, min=0, max=num_experts - 1)
    offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.size(0), device=perm.device)
    return offsets, perm, inv_perm


def _check(top_k_index, num_experts, label):
    from bastile.ops.moe import build_routing

    plan = build_routing(top_k_index, num_experts)
    ref_offsets, ref_perm, ref_inv = _reference(top_k_index, num_experts)
    top_k = top_k_index.shape[1]

    torch.testing.assert_close(plan.offsets, ref_offsets, msg=f"{label}: offsets differ")
    torch.testing.assert_close(plan.perm.long(), ref_perm, msg=f"{label}: perm differs from stable sort")
    torch.testing.assert_close(plan.inv_perm.long(), ref_inv, msg=f"{label}: inv_perm differs")
    torch.testing.assert_close(plan.row_src.long(), ref_perm // top_k, msg=f"{label}: row_src differs")

    # perm and inv_perm must be exact inverses.
    s = plan.perm.numel()
    ident = torch.arange(s, device=plan.perm.device, dtype=torch.int32)
    torch.testing.assert_close(plan.inv_perm[plan.perm.long()], ident, msg=f"{label}: not a bijection")
    print(f"  {label}")


def test_matches_reference_sort():
    """Counting sort must reproduce a stable argsort, its offsets, and its inverse."""
    torch.manual_seed(0)
    for num_tokens, num_experts, top_k in [
        (128, 8, 2),
        (1024, 8, 1),
        (1024, 128, 8),
        (4096, 128, 8),
        (37, 128, 8),  # non-multiple of the tile size
        (1, 8, 2),
    ]:
        idx = torch.randint(0, num_experts, (num_tokens, top_k), device="cuda", dtype=torch.int64)
        _check(idx, num_experts, f"T={num_tokens} E={num_experts} k={top_k}")


def test_imbalanced_and_empty_experts():
    """Routing skew, including experts that receive zero tokens, must still be exact."""
    torch.manual_seed(1)
    num_tokens, num_experts, top_k = 2048, 128, 8

    # Everything routed to a handful of experts; the rest get nothing.
    idx = torch.randint(0, 3, (num_tokens, top_k), device="cuda", dtype=torch.int64)
    _check(idx, num_experts, "all traffic on experts 0-2 (125 empty)")

    # Single expert takes every pair.
    idx = torch.full((num_tokens, top_k), 7, device="cuda", dtype=torch.int64)
    _check(idx, num_experts, "single expert takes everything")

    # Only the last expert.
    idx = torch.full((num_tokens, top_k), num_experts - 1, device="cuda", dtype=torch.int64)
    _check(idx, num_experts, "only the last expert")


def test_expert_parallel_sentinels():
    """Sentinel ids (>= num_experts) get no slot and are flagged with inv_perm == -1."""
    from bastile.ops.moe import build_routing

    torch.manual_seed(2)
    num_tokens, num_experts, top_k = 512, 16, 4
    idx = torch.randint(0, num_experts, (num_tokens, top_k), device="cuda", dtype=torch.int64)
    sentinel_mask = torch.rand(idx.shape, device="cuda") < 0.25
    idx[sentinel_mask] = num_experts + 5  # out-of-range sentinel

    plan = build_routing(idx, num_experts)
    n_valid = int(plan.offsets[-1].item())
    n_sentinel = int(sentinel_mask.sum().item())
    assert n_valid == idx.numel() - n_sentinel, f"expected {idx.numel() - n_sentinel} valid rows, got {n_valid}"

    flat_sentinel = sentinel_mask.reshape(-1)
    assert (plan.inv_perm[flat_sentinel] == -1).all(), "a sentinel was given a sorted position"
    real = plan.inv_perm[~flat_sentinel]
    assert (real >= 0).all() and (real < n_valid).all(), "a real pair landed outside the valid region"
    assert real.unique().numel() == real.numel(), "sorted positions collided"

    # Within the valid region the ordering must still be a stable sort of the real pairs.
    flat = idx.reshape(-1)
    sorted_ids = flat[plan.perm[:n_valid].long()]
    assert (sorted_ids < num_experts).all(), "a sentinel leaked into the valid region"
    assert (sorted_ids.diff() >= 0).all(), "valid region is not grouped by expert"
    print("  sentinels excluded from offsets and flagged with inv_perm == -1")


def test_deterministic():
    """perm must be bit-reproducible: wgrad accumulation order depends on it."""
    from bastile.ops.moe import build_routing

    torch.manual_seed(3)
    idx = torch.randint(0, 128, (4096, 8), device="cuda", dtype=torch.int64)
    first = build_routing(idx, 128)
    ref_perm = first.perm.clone()
    for _ in range(20):
        plan = build_routing(idx, 128)
        assert torch.equal(plan.perm, ref_perm), "perm is not run-to-run deterministic"
    print("  perm is bit-reproducible over 20 runs")


def run_all():
    print("=" * 60)
    print("MoE Routing Tests")
    print("=" * 60)
    test_matches_reference_sort()
    test_imbalanced_and_empty_experts()
    test_expert_parallel_sentinels()
    test_deterministic()
    print("All MoE routing tests passed\n")


if __name__ == "__main__":
    run_all()
