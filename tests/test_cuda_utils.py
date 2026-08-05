"""Unit tests for CUDA helpers and early-stop patience (no GPU required)."""

from __future__ import annotations

import torch

from pipelines.shared.cuda_utils import is_oom
from pipelines.shared.split import early_stop_patience


def test_early_stop_patience_ten_percent():
    assert early_stop_patience(50, fraction=0.1) == 5
    assert early_stop_patience(10, fraction=0.1) == 1
    assert early_stop_patience(1, fraction=0.1) == 1


def test_is_oom_runtime_message():
    assert is_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert is_oom(RuntimeError("out of memory"))
    assert not is_oom(RuntimeError("shape mismatch"))
    assert not is_oom(ValueError("bad arg"))


def test_is_oom_cuda_error_type():
    # OutOfMemoryError exists on torch builds with CUDA stubs as well
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is None:
        return
    assert is_oom(oom_cls("oom"))
