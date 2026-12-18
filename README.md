# Traffic sign detection on Almaty street photos

CSCI1409 Deep Learning, Final Project (Option B). Author: Kramarov Maxim.

**Question.** Does stronger data augmentation make a fine-tuned YOLO detector better on my own
phone photos than the default training setup, with the same training budget?

**Classes:** `0 = crossing` (pedestrian crossing sign), `1 = parking` (parking sign).

**Short answer: no.** Stronger augmentation raised mAP@0.5 on the validation set (DFG, Slovenia),
but not on my own test set (Almaty): 0.648 ± 0.030 against 0.685 ± 0.048 for the default baseline.
The geometric part of the augmentation makes the model find more signs, but draws boxes that are
larger than my labels, so fewer predictions pass IoU 0.5 (see *Error analysis*).

## Repository

| Path | Content |
|---|---|
| `data/test/` | my own test set: 100 photos + YOLO labels, frozen at tag `test-set-v1` ([README](data/test/README.md)) |
| `notebooks/train_colab.ipynb` | full pipeline: data preparation, training, evaluation, analysis |
| `notebooks/train_kaggle.ipynb` | the same training code, used for 8 extra runs on Kaggle |
| `notebooks/demo.ipynb` | one-cell inference demo on a new photo |
| `predictions/` | saved raw test-set predictions of all 15 runs (one CSV per run) |
| `experiments/log.csv` | experiment log, one row per run |
| `experiments/own_eval_test.csv` | test mAP of every run, recomputed from the saved predictions |
| `experiments/threshold_eval.csv` | confidence threshold chosen on validation, P / R / F1 on test |
| `scripts/recompute_map.py` | recomputes every reported test number from `predictions/` without the model |
| `scripts/box_size_analysis.py` | box size analysis from `predictions/` |
| `scripts/blur_privacy.py`, `scripts/resize_test.py` | privacy blurring and resizing of the test photos |
| `figures/` | loss curves, error examples, labeling examples |
| [Release `weights-v1`](https://github.com/MiH0per/kz-traffic-sign-detection/releases/tag/weights-v1) | trained weights (`best.pt`) of all 15 runs |

## Data

**Train / validation: DFG Traffic Sign Dataset** (ViCoS, University of Ljubljana), license
CC BY-NC-SA 4.0, <https://www.vicos.si/resources/dfg/>. D. Tabernik and D. Skočaj,
"Deep Learning for Large-Scale Traffic-Sign Detection and Recognition", IEEE Transactions on
Intelligent Transportation Systems, 2020. The dataset is not stored in this repository.

- Only two DFG categories are used: `III-6` (pedestrian crossing) → class 0, `III-35` (parking) → class 1.
- The official DFG split is kept: DFG `train` → my train, DFG `test` → my validation.
- About 10% background images (no target sign) are added to each split.

| Split | Source | Images | crossing boxes | parking boxes |
|---|---|---|---|---|
| train | DFG train | 337 (307 + 30 background) | 207 | 129 |
| val | DFG test | 137 (125 + 12 background) | 90 | 54 |
| **test** | **my own photos, Almaty** | **100 (78 + 22 negatives)** | **65** | **52** |

**Test set.** 100 phone photos taken by me in Almaty on 15–16 December 2026 and labeled by hand in
makesense.ai. 22 photos contain no target sign; many of them contain look-alike blue signs
(underpass, bus stop, bicycle path, one-way, no entry). Labeling rules, privacy processing and known
label errors are described in [data/test/README.md](data/test/README.md).

![Labeling examples](figures/labeling_examples.png)

**No leakage between splits.** Train and validation come from the DFG authors' split. The test set
comes from another country, another camera (phone instead of a car camera) and another season, and
was collected by me only. The test set was committed and tagged `test-set-v1` before any training.

**Test set versions.** All reported results use `test-set-v1`. During error analysis I found
4 label errors in the test set; they were **not** corrected (see data/test/README.md).
The tag `test-set-v1.1` only records this analysis and is not used for any result.

## Model and training

- **Model:** YOLO11s (Ultralytics), pretrained on COCO, 9.4 M parameters. Backbone with C3k2
  blocks, SPPF and C2PSA (attention) blocks, FPN/PAN neck, anchor-free decoupled detection head
  with 3 output scales.
- **Loss:** box regression = CIoU loss + Distribution Focal Loss (DFL); classification = binary
  cross-entropy (weights box 7.5, cls 0.5, dfl 1.5, Ultralytics defaults).
- **Training:** 60 epochs, image size 640, batch 16, optimizer chosen by Ultralytics
  (`optimizer=auto` → AdamW, lr 0.00167), no early stopping (`patience=0`) so every run gets the
  same budget, `deterministic=True`, seeds 0, 1, 2. The checkpoint with the best validation
  fitness (`best.pt`) is evaluated.

| Config | Change compared to the baseline |
|---|---|
| `baseline` | Ultralytics default augmentation (hsv_h 0.015, hsv_s 0.7, hsv_v 0.4, translate 0.1, scale 0.5, fliplr 0.5, mosaic 1.0) |
| `strong` (main change) | hsv_h 0.02, hsv_s 0.9, hsv_v 0.6, degrees 10, shear 5, perspective 0.0005, translate 0.2, scale 0.7, mixup 0.15 |
| `strong_color` (extra) | only the color part of `strong`: hsv_h 0.02, hsv_s 0.9, hsv_v 0.6 |
| `strong_geom` (extra) | only the geometry + mixup part of `strong` |
| `baseline_noflip` (extra) | baseline without horizontal flip (fliplr 0) |

## Results

All test numbers are on `test-set-v1`, mean ± std over 3 seeds, recomputed from the saved
predictions with `scripts/recompute_map.py`. Validation numbers come from `experiments/log.csv`.

| Config | val mAP@0.5 | **test mAP@0.5** | test AP@0.5 crossing | test AP@0.5 parking | test mAP@0.3 |
|---|---|---|---|---|---|
| **baseline** | 0.868 ± 0.008 | **0.685 ± 0.048** | 0.634 | 0.736 | 0.755 ± 0.039 |
| **strong** | 0.892 ± 0.009 | **0.648 ± 0.030** | 0.481 | 0.814 | 0.806 ± 0.007 |
| strong_color | 0.862 ± 0.008 | 0.645 ± 0.021 | 0.560 | 0.730 | 0.756 ± 0.021 |
| strong_geom | 0.892 ± 0.010 | 0.619 ± 0.085 | 0.443 | 0.795 | 0.829 ± 0.020 |
| baseline_noflip | 0.854 ± 0.017 | 0.706 ± 0.021 | 0.645 | 0.767 | 0.766 ± 0.009 |

Precision and recall on the test set at the confidence threshold that maximizes F1 on validation
(chosen separately for each run, mean over 3 seeds, IoU ≥ 0.5):

| Config | threshold | test P | test R | test F1 | false boxes per negative photo |
|---|---|---|---|---|---|
| baseline | 0.43 | 0.825 | 0.684 | 0.747 | 0.08 |
| strong | 0.25 | 0.617 | 0.692 | 0.652 | 0.24 |
| strong_color | 0.52 | 0.820 | 0.607 | 0.698 | 0.03 |
| strong_geom | 0.30 | 0.632 | 0.689 | 0.652 | 0.33 |
| baseline_noflip | 0.30 | 0.773 | 0.690 | 0.729 | 0.12 |

Loss curves (train and validation) of the main models: [baseline_s0](figures/loss_baseline_s0.svg),
[strong_s0](figures/loss_strong_s0.svg); all other runs have `results.csv` / `results.svg` next
to their weights.

**What the main result shows.** On validation (DFG) the stronger augmentation is better
(+2.4 points mAP@0.5, larger than the seed std), so a choice made on validation would pick it.
On my own photos it is not better: 0.648 ± 0.030 vs 0.685 ± 0.048, a difference smaller than the
seed variation. This is the negative result of the project: validation on Slovenian car-camera
images does not predict the effect of augmentation on Almaty phone photos.

## Error analysis

**1. Box size (annotation convention mismatch).** The model finds the signs but draws larger boxes
than my labels. Median area of the predicted box / labeled box (`scripts/box_size_analysis.py`,
confidence ≥ 0.25):

| Config | crossing: IoU / area ratio | parking: IoU / area ratio |
|---|---|---|
| baseline | 0.61 / 1.65 | 0.74 / 1.32 |
| strong | 0.57 / 1.73 | 0.70 / 1.42 |
| strong_geom | 0.54 / 1.83 | 0.71 / 1.39 |
| strong_color | 0.58 / 1.72 | 0.74 / 1.33 |

DFG boxes include the yellow-green frame of the sign and a small margin; my labels cover only the
blue square (rule written before training). Almaty crossing signs almost always have the frame,
so the mismatch is largest for crossings. The geometric augmentation (rotation, shear, perspective)
makes boxes in training even looser, so `strong` and `strong_geom` find more signs (best mAP@0.3)
but lose at IoU 0.5. The color part alone changes almost nothing.

**2. False boxes on look-alike signs** (negative photos and empty areas): "dead end" sign taken as
parking (IMG_20261215_143603, 125759, 125805), blue arrow / lane signs taken as parking or crossing
(IMG_20261216_160920, 161921, 160715, IMG_20261215_125942), a parking payment machine with a "P"
logo (IMG_20261215_130246), an advertising banner (IMG_20261216_100500).

**3. Wrong class:** crossing signs with the yellow-green frame predicted as parking by the strong
models (IMG_20261216_160547, 095815).

**4. Missed signs:** large close-up crossing signs (DFG has almost only small, distant signs; e.g.
the big crossing sign in IMG_20261216_160524), partly occluded signs (IMG_20261216_160302), very small distant signs.

**5. Label errors in the test set** (not corrected): IMG_20261215_144452 (parking labeled as
crossing), IMG_20261216_095642 (crossing labeled as parking), IMG_20261215_143748 and
IMG_20261216_160524 (one sign not labeled). They count as errors of the model and make the measured
mAP slightly lower than the true one.

![Crossing examples](figures/test_crossing_examples.png)

## Reproducibility

- **Hardware:** NVIDIA Tesla T4 (16 GB). Google Colab: baseline ×3, strong ×3,
  baseline_noflip seed 0. Kaggle: the other 8 extra runs (same code, `notebooks/train_kaggle.ipynb`).
- **Software:** Python 3.13, PyTorch 2.14.1 (CUDA 13.0), Ultralytics 8.4.244; all versions in
  `requirements.txt`.
- **Seeds:** 0, 1, 2 (`seed=s, deterministic=True`).
- **Training a run** (inside the notebooks: `run_experiment(config, seed)`), equivalent command:

```bash
yolo detect train data=data.yaml model=yolo11s.pt epochs=60 imgsz=640 batch=16 patience=0 seed=0 deterministic=True
# strong: add hsv_h=0.02 hsv_s=0.9 hsv_v=0.6 degrees=10 shear=5 perspective=0.0005 translate=0.2 scale=0.7 mixup=0.15
```

- **Recompute the reported test numbers** (no model needed):

```bash
pip install -r requirements.txt
python scripts/recompute_map.py --pred predictions/*.csv --iou 0.5 0.3
python scripts/recompute_map.py --pred predictions/baseline_s0.csv --conf 0.40   # P / R / F1 at a threshold
python scripts/box_size_analysis.py
```

- **Inference demo:** open `notebooks/demo.ipynb` in Colab and run the single cell. It downloads
  the weights from the release and shows the detections; change `IMAGE` to any new photo and
  `CONF` to another threshold.

**Experiment log notes.** `experiments/log.csv` has one row per run: 15 finished runs and 1 failed run (column `status`).
One run failed: `strong_color_s0` on Colab was stopped before the end by the Colab GPU usage limit;
it was repeated from the start on Kaggle. The failed run is in the log as `strong_color_s0_interrupted` (37 of 60 epochs) and is not used. The `test_*` columns in `log.csv` were
computed automatically by Ultralytics at training time and are not used for any choice or reported
number; all reported test numbers are recomputed from the saved predictions on `test-set-v1`.

## AI use

I used Claude (chat assistant) for explanations, project planning, code snippets (data conversion,
privacy blurring, evaluation scripts) and help with writing the report. All code
was reviewed, run and understood by me; all numbers come from my own runs.
