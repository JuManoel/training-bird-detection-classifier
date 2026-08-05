# Models

## Stage 1 — Bird detector (YOLO26)

- Hub: [Ultralytics/YOLO26](https://huggingface.co/Ultralytics/YOLO26)
- Default weights: COCO-pretrained `yolo26x.pt` (class `bird`)
- Used as-is by `avesia-extract` and `avesia-predict` (no fine-tune step)

## Stage 2 — Species classifiers

Trained on **224×224** bird crops under `artifacts/dataset/classify/{train,val}`.

| Architecture | Backend | CLI |
|---|---|---|
| ResNet18 | torchvision | `--architecture resnet18` |
| VGG16 | torchvision | `--architecture vgg16` |
| YOLO26x-cls | Ultralytics | `--architecture yolo26x-cls` |

```bash
uv run avesia-train-cls --architecture resnet18 --epochs 50 --imgsz 224
uv run avesia-train-cls --architecture vgg16 --epochs 50
uv run avesia-train-cls --architecture yolo26x-cls --epochs 50
# train all and write comparison.json (best by macro F1)
uv run avesia-train-cls --architecture all --epochs 50
```

Shared protocol: seed 42, input 224, AdamW + cosine schedule (torchvision), ImageNet normalization, metrics = accuracy + macro precision/recall/F1. Early stopping after ~10% of epochs with no val improvement (`f1_macro` for torchvision; Ultralytics val fitness for YOLO-cls). Default batch starts at 1024 and halves on OOM; empty `--device` picks the freest GPU by VRAM and tries others before reducing batch. Checkpoints land in `artifacts/runs/train_cls/<arch>/best.pt` with `class_to_idx.json` and confusion matrix.

## Classifier metrics (val JSON)

Re-evaluate trained classifiers on `artifacts/dataset/classify/val` without images:

```bash
uv run avesia-cls-metrics
uv run avesia-cls-metrics --architecture resnet18
```

Writes under `artifacts/runs/cls_metrics/`:
- `class_counts.json` — samples per class on val (imbalance)
- `summary.json` — overall metrics for each evaluated model
- `<arch>/metrics.json` — overall + per-class P/R/F1 + row-normalized confusion matrix

## Inference (detector → classifier)

```bash
uv run avesia-predict --source path/to/image.jpg --architecture resnet18
uv run avesia-predict --source path/to/dir --compare
```

Each detection is cropped with the same padding/resize as training, then classified. JSON fields include `xyxy`, `det_conf`, `species`, `cls_conf`, `classifier`, and `top_k`. `--compare` runs all available classifiers without ensembling.
