"""Evaluate trained species classifiers on the classify val split (JSON only)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from pipelines.cls_metrics.domain import ClsMetricsConfig
from pipelines.shared.logging_utils import setup_logging
from pipelines.shared.metrics import compute_detailed_classification_report
from pipelines.shared.paths import ProjectPaths, get_project_root
from pipelines.train_classifier.infrastructure.models import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_torchvision_checkpoint,
)

logger = setup_logging(name="avesia.cls_metrics")

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _resolve_device(device: str) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _arch_dir_name(architecture: str) -> str:
    return architecture.replace("-", "_")


def _load_class_to_idx(weights: Path, val_dir: Path) -> dict[str, int]:
    sidecar = weights.parent / "class_to_idx.json"
    if sidecar.exists():
        return json.loads(sidecar.read_text(encoding="utf-8"))
    class_names = sorted(p.name for p in val_dir.iterdir() if p.is_dir())
    return {name: i for i, name in enumerate(class_names)}


def _class_names_from_idx(class_to_idx: dict[str, int]) -> list[str]:
    return [name for name, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]


def count_val_class_samples(val_dir: Path) -> list[dict]:
    """Count images per class folder under val/."""
    rows: list[dict] = []
    for class_dir in sorted(p for p in val_dir.iterdir() if p.is_dir()):
        count = sum(1 for f in class_dir.iterdir() if f.is_file() and f.suffix.lower() in _IMAGE_EXTS)
        rows.append({"class": class_dir.name, "count": count})
    return rows


@torch.no_grad()
def _predict_torchvision(
    architecture: str,
    weights: Path,
    val_dir: Path,
    class_to_idx: dict[str, int],
    device: torch.device,
    imgsz: int,
    batch: int,
    num_workers: int,
) -> tuple[list[int], list[int]]:
    class_names = _class_names_from_idx(class_to_idx)
    num_classes = len(class_names)
    model, _ckpt = load_torchvision_checkpoint(weights, architecture, num_classes, device)

    tf = transforms.Compose(
        [
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    ds = datasets.ImageFolder(str(val_dir), transform=tf)
    # Remap ImageFolder labels to checkpoint class_to_idx
    folder_to_ckpt = {name: class_to_idx[name] for name in ds.classes if name in class_to_idx}
    loader = DataLoader(
        ds,
        batch_size=batch,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    y_true: list[int] = []
    y_pred: list[int] = []
    # ImageFolder uses its own class index order; map via class name
    idx_to_name = {i: name for name, i in ds.class_to_idx.items()}

    for images, labels in tqdm(loader, desc=f"eval {architecture}", leave=False):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu().tolist()
        for folder_idx, pred_id in zip(labels.tolist(), preds):
            name = idx_to_name[folder_idx]
            if name not in folder_to_ckpt:
                continue
            y_true.append(folder_to_ckpt[name])
            y_pred.append(int(pred_id))
    return y_true, y_pred


def _predict_yolo_cls(
    weights: Path,
    val_dir: Path,
    class_to_idx: dict[str, int],
    device_str: str,
    imgsz: int,
) -> tuple[list[int], list[int]]:
    cfg = get_project_root() / "artifacts" / "ultralytics_config"
    cfg.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg))
    from ultralytics import YOLO

    model = YOLO(str(weights))
    y_true: list[int] = []
    y_pred: list[int] = []
    class_names = _class_names_from_idx(class_to_idx)

    for class_name in tqdm(class_names, desc="eval yolo26x-cls", leave=False):
        class_dir = val_dir / class_name
        if not class_dir.is_dir():
            continue
        true_id = class_to_idx[class_name]
        for img_path in sorted(class_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in _IMAGE_EXTS:
                continue
            kwargs: dict = {"source": str(img_path), "imgsz": imgsz, "verbose": False}
            if device_str:
                kwargs["device"] = device_str
            results = model.predict(**kwargs)
            if not results or results[0].probs is None:
                continue
            y_true.append(true_id)
            y_pred.append(int(results[0].probs.top1))
    return y_true, y_pred


def _evaluate_one(
    architecture: str,
    weights: Path,
    config: ClsMetricsConfig,
    val_dir: Path,
) -> dict:
    class_to_idx = _load_class_to_idx(weights, val_dir)
    class_names = _class_names_from_idx(class_to_idx)
    device = _resolve_device(config.device)
    device_str = config.device or (str(device) if device.type == "cuda" else "cpu")

    if architecture == "yolo26x-cls":
        y_true, y_pred = _predict_yolo_cls(
            weights, val_dir, class_to_idx, device_str, config.imgsz
        )
    else:
        y_true, y_pred = _predict_torchvision(
            architecture,
            weights,
            val_dir,
            class_to_idx,
            device,
            config.imgsz,
            config.batch,
            config.num_workers,
        )

    report = compute_detailed_classification_report(y_true, y_pred, class_names)
    return {
        "architecture": architecture,
        "split": "val",
        "weights": str(weights),
        **report,
    }


def run_cls_metrics(config: ClsMetricsConfig) -> dict:
    """Evaluate configured classifiers on val and write JSON artifacts."""
    val_dir = config.data_dir / "val"
    if not val_dir.is_dir():
        raise FileNotFoundError(f"Expected val split at {val_dir}")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    paths = ProjectPaths.from_root()

    class_counts = count_val_class_samples(val_dir)
    (config.output_dir / "class_counts.json").write_text(
        json.dumps(class_counts, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("Wrote class counts (%d classes) → %s", len(class_counts), config.output_dir)

    summary_rows: list[dict] = []
    for architecture in config.architectures:
        arch_fs = _arch_dir_name(architecture)
        weights = paths.classifier_best(arch_fs)
        if not weights.exists():
            logger.warning("Skipping %s — missing checkpoint %s", architecture, weights)
            summary_rows.append(
                {
                    "architecture": architecture,
                    "skipped": True,
                    "reason": f"missing checkpoint: {weights}",
                }
            )
            continue

        logger.info("Evaluating %s on %s", architecture, val_dir)
        metrics = _evaluate_one(architecture, weights, config, val_dir)
        out_arch = config.output_dir / arch_fs
        out_arch.mkdir(parents=True, exist_ok=True)
        (out_arch / "metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        logger.info(
            "%s → acc=%.4f f1=%.4f n=%d → %s",
            architecture,
            metrics["overall"]["accuracy"],
            metrics["overall"]["f1"],
            metrics["n"],
            out_arch / "metrics.json",
        )
        summary_rows.append(
            {
                "architecture": architecture,
                "skipped": False,
                "n": metrics["n"],
                "overall": metrics["overall"],
                "metrics_path": str(out_arch / "metrics.json"),
            }
        )

    summary = {"split": "val", "data_dir": str(config.data_dir), "models": summary_rows}
    (config.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("Wrote summary → %s", config.output_dir / "summary.json")
    return summary
