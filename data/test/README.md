# Test set (own photos, Almaty)

- 100 phone photos taken in Almaty on 15-16 December 2026 (winter, daylight and dusk).
- 78 images contain at least one target sign, 22 images contain no target sign (negatives,
  including look-alike signs: underpass, bus stop, bicycle path, one-way, no entry).
- Boxes: 65 crossing, 52 parking (117 in total).
- Labeled by hand in makesense.ai, YOLO format, classes: 0 = crossing, 1 = parking.

## Labeling rules
- The box covers the blue square of the sign, without the yellow-green frame
  and without supplementary plates below the sign.
- Partly occluded signs are labeled with the full extent of the sign if the sign is recognizable.
- Small distant signs are labeled if they are recognizable when zoomed in.
- The back side of signs and look-alike signs are not labeled.

## Privacy
License plates, faces and phone screens were blurred with `scripts/blur_privacy.py`,
and EXIF metadata (including GPS) was removed. Images were downscaled to max 2048 px
with `scripts/resize_test.py`. Original photos are not published.

This test set was committed and tagged `test-set-v1` before any model training.

## Known label errors (found during error analysis, not corrected)
The test set is used exactly as frozen at tag `test-set-v1`; all reported results use it.
During error analysis, 4 label errors were found:
- wrong class: IMG_20261215_144452 (parking sign labeled as crossing),
  IMG_20261216_095642 (crossing sign labeled as parking);
- missed signs: IMG_20261215_143748 (one crossing), IMG_20261216_160524 (one parking).
The labels were not changed. These errors make the measured mAP slightly lower than the true one.
Tag `test-set-v1.1` only records this analysis and is not used for any result.