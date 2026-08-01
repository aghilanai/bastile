"""Kernel warmup, autotuning, and cache management for Bastile.

The autotuner is deliberately simple: time each candidate config on the real
inputs with CUDA events, keep the winner, and persist it per (GPU, op,
shape-bucket) under ~/.cache/bastile so later runs skip the search entirely.
Candidate lists should be short (2-6 entries) — this runs inline on the first
training step for each new shape bucket.
"""

import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_CACHE_DIR = Path.home() / ".cache" / "bastile"

# op_name -> {cache_key: winning config index encoded as the config itself}
_memory_cache: dict[str, dict[str, dict]] = {}
_gpu_name: str | None = None


def clear_cache():
    """Clear disk-based kernel caches."""
    _memory_cache.clear()
    if not _CACHE_DIR.exists():
        return
    for f in _CACHE_DIR.glob("*.json"):
        try:
            f.unlink()
        except OSError:
            pass


def _gpu_key() -> str:
    global _gpu_name
    if _gpu_name is None:
        _gpu_name = torch.cuda.get_device_name().replace(" ", "_") if torch.cuda.is_available() else "cpu"
    return _gpu_name


def _disk_path(op_name: str) -> Path:
    return _CACHE_DIR / f"autotune_{op_name}_{_gpu_key()}.json"


def _load_disk(op_name: str) -> dict[str, dict]:
    path = _disk_path(op_name)
    if not path.exists():
        return {}
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}


def _save_disk(op_name: str, cache: dict[str, dict]) -> None:
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = _disk_path(op_name).with_suffix(".json.tmp")
        with open(tmp, "w") as fh:
            json.dump(cache, fh, indent=1, sort_keys=True)
        tmp.replace(_disk_path(op_name))
    except OSError as exc:
        logger.debug("autotune cache write skipped: %s", exc)


def pow2_bucket(n: int) -> int:
    """Round up to a power of two so nearby shapes share one tuning entry."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def autotune(
    op_name: str,
    shape_key: str,
    candidates: Sequence[dict],
    run: Callable[[dict], None],
    *,
    warmup: int = 2,
    rep: int = 5,
) -> dict:
    """Pick the fastest config for (op_name, shape_key) and cache the choice.

    Args:
        op_name: stable kernel identifier, e.g. "moe_up_swiglu".
        shape_key: bucketed shape signature, e.g. f"s{pow2_bucket(S)}_h2048".
            Bucket aggressively — every distinct key pays one search.
        candidates: JSON-serializable config dicts (tile sizes, occupancy...).
            The first entry is the default and the fallback on any error.
        run: launches the kernel once with the given config on REAL inputs.
            Must be safe to call repeatedly (idempotent writes are fine).

    Returns the winning config dict. On any timing failure, returns
    candidates[0] and does not poison the cache.
    """
    if len(candidates) == 1:
        return candidates[0]

    per_op = _memory_cache.setdefault(op_name, None)
    if per_op is None:
        per_op = _load_disk(op_name)
        _memory_cache[op_name] = per_op

    hit = per_op.get(shape_key)
    if hit is not None:
        return hit

    best_cfg = candidates[0]
    best_ms = float("inf")
    try:
        stream = torch.cuda.current_stream()
        for cfg in candidates:
            try:
                for _ in range(warmup):
                    run(cfg)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record(stream)
                for _ in range(rep):
                    run(cfg)
                end.record(stream)
                end.synchronize()
                ms = start.elapsed_time(end) / rep
            except Exception as exc:  # bad config (e.g. tile too big) — skip it
                logger.debug("autotune %s: config %s failed: %s", op_name, cfg, exc)
                continue
            if ms < best_ms:
                best_ms, best_cfg = ms, cfg
        logger.info("autotune %s[%s]: picked %s (%.3f ms)", op_name, shape_key, best_cfg, best_ms)
    except Exception as exc:
        logger.debug("autotune %s skipped: %s", op_name, exc)
        return candidates[0]

    per_op[shape_key] = best_cfg
    _save_disk(op_name, per_op)
    return best_cfg


def warmup_all_kernels(
    batch_size: int = 4,
    seq_len: int = 512,
    hidden_size: int = 2048,
    intermediate_size: int = 5504,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    """
    Warmup all registered CuTile kernels with typical tensor shapes.

    Call this once after bastile.apply() to pre-compile all kernels and
    avoid JIT compilation overhead during training.
    """
    if not torch.cuda.is_available():
        return

    try:
        from .ops.rms_norm import rms_norm
        from .ops.swiglu import swiglu

        BT = batch_size * seq_len

        x = torch.randn(BT, hidden_size, dtype=dtype, device=device)
        weight = torch.ones(hidden_size, dtype=dtype, device=device)
        for _ in range(3):
            _ = rms_norm(x, weight, eps=1e-6)
        torch.cuda.synchronize()

        gate = torch.randn(BT, intermediate_size, dtype=dtype, device=device)
        up = torch.randn(BT, intermediate_size, dtype=dtype, device=device)
        for _ in range(3):
            _ = swiglu(gate, up)
        torch.cuda.synchronize()

    except Exception as e:
        logging.debug(f"Warmup skipped: {e}")
