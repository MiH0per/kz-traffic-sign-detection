"""Blur privacy regions (class 2) and strip EXIF before publishing the test set.

Input:  original photos + makesense YOLO labels with classes
        0 = crossing, 1 = parking, 2 = privacy (plates, faces, screens).
Output: blurred photos without EXIF (no GPS) + labels with classes 0 and 1 only.

Usage: put this file next to the test_set folder and run
    python blur_privacy.py
"""
from pathlib import Path
from PIL import Image, ImageFilter, ImageOps

SRC_IMAGES = Path("test_set/images")     # originals, never pushed to GitHub
SRC_LABELS = Path("test_set/labels")     # makesense export (classes 0, 1, 2)
DST_IMAGES = Path("test_public/images")  # goes to the repository
DST_LABELS = Path("test_public/labels")
PRIVACY_CLASS = 2
PAD = 0.15  # enlarge each privacy box by 15% on every side
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def to_pixels(xc, yc, w, h, W, H, pad=0.0):
    """Convert a normalized YOLO box to pixel corners, clipped to the image."""
    w, h = w * (1 + 2 * pad), h * (1 + 2 * pad)
    x1, y1 = max(0, int((xc - w / 2) * W)), max(0, int((yc - h / 2) * H))
    x2, y2 = min(W, int((xc + w / 2) * W)), min(H, int((yc + h / 2) * H))
    return x1, y1, x2, y2


def overlaps(a, b):
    """True if two pixel boxes (x1, y1, x2, y2) intersect."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


DST_IMAGES.mkdir(parents=True, exist_ok=True)
DST_LABELS.mkdir(parents=True, exist_ok=True)

images = sorted(p for p in SRC_IMAGES.iterdir() if p.suffix.lower() in IMAGE_EXTS)
total_signs = total_blurred = 0

for img_path in images:
    # Apply the phone's rotation tag so pixels match what makesense displayed
    img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
    W, H = img.size

    label_path = SRC_LABELS / f"{img_path.stem}.txt"
    lines = label_path.read_text().splitlines() if label_path.exists() else []

    sign_lines, sign_boxes, privacy_boxes = [], [], []
    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue
        cls = int(parts[0])
        xc, yc, w, h = map(float, parts[1:])  # normalized YOLO box
        if cls == PRIVACY_CLASS:
            privacy_boxes.append(to_pixels(xc, yc, w, h, W, H, pad=PAD))
        else:
            sign_lines.append(line.strip())  # sign labels are kept unchanged
            sign_boxes.append(to_pixels(xc, yc, w, h, W, H))

    for box in privacy_boxes:
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            continue
        if any(overlaps(box, s) for s in sign_boxes):
            print(f"WARNING {img_path.name}: a privacy box touches a sign box, check it")
        # Pixelate, then blur, so the text cannot be recovered
        region = img.crop(box)
        small = region.resize((max(1, (x2 - x1) // 16), max(1, (y2 - y1) // 16)))
        region = small.resize(region.size).filter(ImageFilter.GaussianBlur(4))
        img.paste(region, (x1, y1))

    # Saving without the exif argument drops all metadata, including GPS
    img.save(DST_IMAGES / f"{img_path.stem}.jpg", quality=95)
    (DST_LABELS / f"{img_path.stem}.txt").write_text(
        "\n".join(sign_lines) + ("\n" if sign_lines else "")
    )
    total_signs += len(sign_lines)
    total_blurred += len(privacy_boxes)
    print(f"{img_path.name}: {len(sign_lines)} signs, {len(privacy_boxes)} blurred")

print(f"\nDone: {len(images)} images, {total_signs} sign boxes, {total_blurred} blurred regions")
print(f"Output: {DST_IMAGES.resolve()}")