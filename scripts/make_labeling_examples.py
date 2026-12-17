"""Make figures/labeling_examples.png: labeled examples of the labeling rules for the README.

Usage (from the repository root):
    python scripts/make_labeling_examples.py
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

IMAGES = Path("data/test/images")
LABELS = Path("data/test/labels")
OUT = Path("figures/labeling_examples.png")
COLORS = {0: (0, 200, 0), 1: (0, 120, 255)}   # crossing = green, parking = blue
TILE = 420

# (image, zoom: index of a box and a zoom factor, or a fixed center (x, y) and side as fractions
#  of the image, caption)
EXAMPLES = [
    ("IMG_20261216_161758", (0, 2.5), "Tight box on the blue square,\nyellow-green frame excluded"),
    ("IMG_20261216_160302", (0, 3.0), "Partly occluded sign:\nfull extent of the sign labeled"),
    ("IMG_20261216_160524", (2, 8.0), "Small distant signs are labeled\nif recognizable when zoomed in"),
    ("IMG_20261216_161517", ((0.52, 0.81), 0.3), "Look-alike sign (underpass):\nnot labeled (negative image)"),
]


def read_boxes(img, stem):
    """YOLO label file -> list of (class, x1, y1, x2, y2) in pixels."""
    W, H = img.size
    boxes = []
    lbl = LABELS / f"{stem}.txt"
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            if line.strip():
                c, xc, yc, w, h = map(float, line.split())
                boxes.append((int(c), (xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H))
    return boxes


tiles = []
for stem, (where, zoom), caption in EXAMPLES:
    img = Image.open(IMAGES / f"{stem}.jpg").convert("RGB")
    W, H = img.size
    boxes = read_boxes(img, stem)
    if isinstance(where, int):  # zoom on one labeled box
        _, x1, y1, x2, y2 = boxes[where]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(zoom * max(x2 - x1, y2 - y1), 300)
    else:                       # fixed region (image without labels)
        cx, cy, side = where[0] * W, where[1] * H, zoom * W
    left, top = int(cx - side / 2), int(cy - side / 2)
    img = img.crop((left, top, left + int(side), top + int(side)))
    draw = ImageDraw.Draw(img)
    for c, x1, y1, x2, y2 in boxes:  # box coordinates shifted into the crop
        draw.rectangle([x1 - left, y1 - top, x2 - left, y2 - top], outline=COLORS[c],
                       width=max(3, int(side) // 100))
    img.thumbnail((TILE, TILE))
    tile = Image.new("RGB", (TILE, TILE + 60), "white")
    tile.paste(img, ((TILE - img.width) // 2, (TILE - img.height) // 2))
    ImageDraw.Draw(tile).multiline_text((10, TILE + 5), caption, fill="black",
                                        font=ImageFont.load_default(size=18))
    tiles.append(tile)

sheet = Image.new("RGB", (TILE * len(tiles), TILE + 60), "white")
for i, t in enumerate(tiles):
    sheet.paste(t, (i * TILE, 0))
OUT.parent.mkdir(exist_ok=True)
sheet.save(OUT)
print("saved", OUT)
