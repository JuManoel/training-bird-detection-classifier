"""CLI for species classifier metrics on the val split (JSON only)."""

from __future__ import annotations

import argparse
from pathlib import Path

from pipelines.cls_metrics.application import run_cls_metrics
from pipelines.cls_metrics.domain import SUPPORTED_ARCHITECTURES, ClsMetricsConfig
from pipelines.shared.paths import ProjectPaths


def build_parser() -> argparse.ArgumentParser:
    paths = ProjectPaths.from_root()
    p = argparse.ArgumentParser(
        description="Evaluate trained classifiers on classify/val; write JSON metrics only"
    )
    p.add_argument(
        "--data",
        type=str,
        default=str(paths.dataset_classify),
        help="ImageFolder root with train/ and val/ species folders",
    )
    p.add_argument(
        "--architecture",
        type=str,
        choices=[*SUPPORTED_ARCHITECTURES, "all"],
        default="all",
        help="Model to evaluate, or 'all' for every trained classifier",
    )
    p.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output root (default: artifacts/runs/cls_metrics)",
    )
    p.add_argument("--imgsz", type=int, default=256)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", type=str, default="")
    p.add_argument("--workers", type=int, default=4)
    return p


def main(argv: list[str] | None = None) -> None:
    paths = ProjectPaths.from_root()
    args = build_parser().parse_args(argv)
    data_dir = Path(args.data)
    out = Path(args.out) if args.out else paths.cls_metrics_run

    if args.architecture == "all":
        architectures = SUPPORTED_ARCHITECTURES
    else:
        architectures = (args.architecture,)

    config = ClsMetricsConfig(
        data_dir=data_dir,
        output_dir=out,
        architectures=architectures,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        num_workers=args.workers,
    )
    run_cls_metrics(config)


if __name__ == "__main__":
    main()
