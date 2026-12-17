"""Downscale the public test images to max 2048 px on the long side.
YOLO labels are normalized (0..1), so they stay valid after resizing.
Images that are already small enough are skipped, so the script can be re-run safely."""
import time
from pathlib import Path
from PIL import Image

MAX_SIDE = 2048

for p in sorted(Path("test_public/images").glob("*.jpg")):
    with Image.open(p) as f:
        img = f.copy()  # load into memory and close the file before overwriting it
    if max(img.size) <= MAX_SIDE:
        continue  # already resized in an earlier run
    img.thumbnail((MAX_SIDE, MAX_SIDE))  # keeps the aspect ratio
    for attempt in range(3):
        try:
            img.save(p, quality=90)
            break
        except OSError:  # OneDrive can lock a file while it syncs
            time.sleep(2)
    else:
        print("FAILED", p.name)
        continue
    print(p.name, img.size)