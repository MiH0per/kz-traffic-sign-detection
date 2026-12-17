"""Box size analysis on the test set from saved predictions (no model needed).

For every labeled sign, the best prediction of the same class with confidence >= 0.25 is found.
Reported per config and class (all seeds pooled): share of signs found (IoU >= 0.1),
median IoU and median area ratio (predicted box area / labeled box area).

Usage (from the repository root):
    python scripts/box_size_analysis.py
"""
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from PIL import Image

PRED_DIR = Path("predictions")
IMAGES = Path("data/test/images")
LABELS = Path("data/test/labels")
NAMES = {0: "crossing", 1: "parking"}
CONF = 0.25


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


# Ground truth in pixels
gt = defaultdict(list)
for img in sorted(IMAGES.glob("*.jpg")):
    W, H = Image.open(img).size
    lbl = LABELS / f"{img.stem}.txt"
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            if line.strip():
                c, xc, yc, w, h = map(float, line.split())
                gt[img.name].append((int(c), ((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H)))

stats = defaultdict(lambda: {"n": 0, "found": 0, "iou": [], "ratio": []})
for pred_file in sorted(PRED_DIR.glob("*.csv")):
    config = pred_file.stem.rsplit("_s", 1)[0]
    preds = defaultdict(list)
    with open(pred_file, newline="") as f:
        for r in csv.DictReader(f):
            if float(r["conf"]) >= CONF:
                preds[r["image"]].append((int(r["cls"]), tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))))
    for name, boxes in gt.items():
        for c, g in boxes:
            s = stats[(config, NAMES[c])]
            s["n"] += 1
            same = [p for pc, p in preds.get(name, []) if pc == c]
            if not same:
                continue
            best = max(same, key=lambda p: iou(g, p))
            if iou(g, best) >= 0.1:
                s["found"] += 1
                s["iou"].append(iou(g, best))
                s["ratio"].append(area(best) / area(g))

print(f"{'config':16} {'class':9} {'found':>6} {'median IoU':>11} {'median area ratio':>18}")
for (config, cls), s in sorted(stats.items()):
    print(f"{config:16} {cls:9} {s['found'] / s['n']:6.2f} {statistics.median(s['iou']):11.2f} "
          f"{statistics.median(s['ratio']):18.2f}")
