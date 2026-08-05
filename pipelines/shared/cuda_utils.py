"""CUDA device ranking and OOM helpers for training."""

from __future__ import annotations

import gc

from pipelines.shared.logging_utils import setup_logging

logger = setup_logging(name="avesia.cuda")


def release_cuda_memory() -> None:
    """Drop Python refs and free cached CUDA allocations."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def gpus_by_free_memory() -> list[int]:
    """Return CUDA device indices sorted by free VRAM (descending)."""
    import torch

    if not torch.cuda.is_available():
        return []

    ranked: list[tuple[int, int]] = []
    for i in range(torch.cuda.device_count()):
        free_bytes, _total = torch.cuda.mem_get_info(i)
        ranked.append((i, free_bytes))
    ranked.sort(key=lambda t: t[1], reverse=True)

    for idx, free in ranked:
        logger.info(
            "CUDA:%d free=%.0f MiB (%s)",
            idx,
            free / (1024 * 1024),
            torch.cuda.get_device_name(idx),
        )
    return [idx for idx, _ in ranked]


def is_oom(exc: BaseException) -> bool:
    """True if exc is a CUDA / allocator out-of-memory error."""
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except (ImportError, AttributeError):
        pass
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "out of memory" in msg or "cuda out of memory" in msg
    return False
