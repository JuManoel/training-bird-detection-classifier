"""Domain config for classifier metrics evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pipelines.train_classifier.domain import SUPPORTED_ARCHITECTURES

__all__ = ["SUPPORTED_ARCHITECTURES", "ClsMetricsConfig"]


@dataclass(frozen=True)
class ClsMetricsConfig:
    data_dir: Path
    output_dir: Path
    architectures: tuple[str, ...]
    imgsz: int = 256
    batch: int = 32
    device: str = ""
    num_workers: int = 4
