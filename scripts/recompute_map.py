"""Recompute test-set metrics from saved files, without running the model.

Inputs:
  - saved predictions: one CSV per run with columns image, cls, conf, x1, y1, x2, y2
    (pixel coordinates in the test image), made by the notebook cell "Export predictions";
  - ground truth: the YOLO label files of the test set (data/test/labels) and the test images
    (needed only for their width and height).

Examples:
  # mAP@0.5 of one run on the current test labels (v1.1)
  python scripts/recompute_map.py --pred predictions/baseline_s0.csv

  # all runs at once, also at IoU 0.3
  python scripts/recompute_map.py --pred predictions/*.csv --iou 0.5 0.3

  # precision / recall / F1 at a confidence threshold (e.g. the one chosen on validation)
  python scripts/recompute_map.py --pred predictions/baseline_s0.csv --conf 0.4

  # the original test labels (tag test-set-v1)
  git worktree add ../test-v1 test-set-v1
  python scripts/recompute_map.py --pred predictions/*.csv --labels ../test-v1/data/test/labels
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

NAMES = {0: "crossing", 1: "parking"}


def load_gt(labels_dir, images_dir):
    """YOLO labels -> {image name: boxes in pixels (x1, y1, x2, y2) and class ids}."""
    gt = {}
    for img in sorted(Path(images_dir).glob("*.jpg")):
        W, H = Image.open(img).size
        boxes, labels = [], []
        lbl = Path(labels_dir) / f"{img.stem}.txt"
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                if not line.strip():
                    continue
                c, xc, yc, w, h = map(float, line.split())
                boxes.append([(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H])
                labels.append(int(c))
        gt[img.name] = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                        "labels": torch.tensor(labels, dtype=torch.int64)}
    return gt


def load_pred(pred_csv, image_names):
    """Prediction CSV -> {image name: boxes, scores, class ids}. Images without rows get no boxes."""
    rows = defaultdict(list)
    with open(pred_csv, newline="") as f:
        for r in csv.DictReader(f):
            rows[r["image"]].append(r)
    preds = {}
    for name in image_names:
        rs = rows.get(name, [])
        preds[name] = {
            "boxes": torch.tensor([[float(r[k]) for k in ("x1", "y1", "x2", "y2")] for r in rs],
                                  dtype=torch.float32).reshape(-1, 4),
            "scores": torch.tensor([float(r["conf"]) for r in rs], dtype=torch.float32),
            "labels": torch.tensor([int(r["cls"]) for r in rs], dtype=torch.int64),
        }
    return preds


def map_at(preds, gts, iou):
    """COCO-style mAP and per-class AP at one IoU threshold (top 100 boxes per image)."""
    metric = MeanAveragePrecision(iou_thresholds=[iou], class_metrics=True)
    metric.warn_on_many_detections = False
    metric.update(preds, gts)
    r = metric.compute()
    per_class = dict(zip(r["classes"].tolist(), r["map_per_class"].tolist()))
    return float(r["map"]), per_class


def pr_at(preds, gts, conf, iou_thr=0.5):
    """Precision, recall, F1 at one confidence threshold (greedy matching, same class)."""
    tp = fp = n_gt = 0
    for p, g in zip(preds, gts):
        keep = p["scores"] >= conf
        order = p["scores"][keep].argsort(descending=True)
        pb, pl = p["boxes"][keep][order], p["labels"][keep][order]
        n_gt += len(g["boxes"])
        used = torch.zeros(len(g["boxes"]), dtype=torch.bool)
        ious = box_iou(pb, g["boxes"]) if len(pb) and len(g["boxes"]) else None
        for k in range(len(pb)):
            matched = False
            if ious is not None:
                ok = (g["labels"] == pl[k]) & ~used & (ious[k] >= iou_thr)
                if ok.any():
                    used[int(torch.where(ok, ious[k], torch.tensor(-1.0)).argmax())] = True
                    matched = True
            tp += matched
            fp += not matched
    P = tp / max(tp + fp, 1)
    R = tp / max(n_gt, 1)
    return P, R, 2 * P * R / max(P + R, 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", nargs="+", required=True, help="prediction CSV file(s), one per run")
    ap.add_argument("--labels", default="data/test/labels", help="folder with YOLO label files")
    ap.add_argument("--images", default="data/test/images", help="folder with the test images")
    ap.add_argument("--iou", nargs="+", type=float, default=[0.5], help="IoU threshold(s) for mAP")
    ap.add_argument("--conf", type=float, default=None,
                    help="also report precision / recall / F1 at this confidence threshold")
    args = ap.parse_args()

    gt = load_gt(args.labels, args.images)
    names = list(gt)
    gts = [gt[n] for n in names]
    n_boxes = sum(len(g["boxes"]) for g in gts)
    print(f"test images: {len(names)}, labeled boxes: {n_boxes}, labels: {args.labels}\n")

    for pred_file in sorted(args.pred):
        pred = load_pred(pred_file, names)
        preds = [pred[n] for n in names]
        parts = [Path(pred_file).stem]
        for iou in args.iou:
            m, per_class = map_at(preds, gts, iou)
            cls_txt = ", ".join(f"{NAMES[c]} {per_class.get(c, float('nan')):.3f}" for c in NAMES)
            parts.append(f"mAP@{iou}: {m:.3f} ({cls_txt})")
        if args.conf is not None:
            P, R, F1 = pr_at(preds, gts, args.conf)
            parts.append(f"conf {args.conf}: P {P:.3f} R {R:.3f} F1 {F1:.3f}")
        print(" | ".join(parts))


if __name__ == "__main__":
    main()
