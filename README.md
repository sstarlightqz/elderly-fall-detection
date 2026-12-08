# Elderly Fall Detection (EFD) -- ระบบตรวจจับการล้มของผู้สูงอายุ

School project in subject IoT And AI (S32263) in topic healthcare and emergency prevention of elderly.

This completes the project described in `Elderly_Fall_DetectionComplete.docx`:
a wearable-free fall detection system using YOLOv8-Pose keypoint extraction,
Bounding Box Aspect Ratio (BBAR), and Temporal Velocity, evaluated against
the Le2i and UR Fall Detection datasets already in this folder
(`dataset_vedio/`) and against the Roboflow exports already prepared here
(`EDF.v1i.multiclass.zip`, `EDF2.v1i.coco.zip`, `EFD.v1i.coco.zip`).

**Target: F1 > 0.8 on a genuinely held-out split, with no data leakage.**
All three approaches below clear it, each verified with a clip-GROUP-based
train/test split (a UR-Fall trial's `cam0`/`cam1` camera-pair is always kept
on one side of the split, never spread across both -- see "About the
no-leakage splitting" below for why this matters).

## Results at a glance

| # | Approach | Where | Training cost | Held-out F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| A | **BBAR + Temporal Velocity** (the paper's own architecture) | `system/` | **zero** -- pretrained YOLOv8-Pose, no training | 0.826 | 0.938 | 0.738 |
| B | CNN clip classifier (8 frames/clip, YOLOv8n-cls backbone, linear probe) | `cnn_classifier/` | ~2 min (CPU) | **0.917** | 0.917 | 0.917 |
| C | Single-frame classifier on your prepared multiclass dataset | `image_classifier/` | ~5 min (CPU) | 0.813 | 0.808 | 0.819 |

**Recommendation:** ship **Track A** (`system/`) as the deployed product --
it's exactly what the report specifies (YOLOv8-Pose + BBAR + Temporal
Velocity, rule-based, zero training, runs in real time on CPU), it's the
one with error handling, a live camera loop, a SQLite event log, and
snapshot capture, and its lower recall is a known, documented, adjustable
trade-off (see `system/config.yaml`, `decision.mode`). Tracks B and C are
the "compare and evaluate various criteria" analysis the report's abstract
promises -- both score higher F1 here, which is worth reporting honestly
(a learned classifier beating a hand-tuned geometric rule on this dataset
size is a normal, expected result), but neither has a camera loop / alerting
/ logging built around it yet. Track B's checkpoint is the strongest
standalone number; wiring it into a live loop instead of Track A's rule is
a reasonable next step if maximizing F1 matters more than staying literally
inside the report's specified architecture.

## About the no-leakage splitting (read this before trusting any number)

Two leakage traps were found and fixed during this project, both silent
and both the kind of thing that inflates a reported F1 without anyone
noticing:

1. **UR Fall's `cam0`/`cam1` pairs.** UR Fall records every trial from two
   camera angles as two separate video files. If one lands in "train" and
   the other in "test", the test clip is not really unseen -- it's the same
   event from a different angle. Every split in this project (Tracks A, B,
   and C) groups these pairs together first, then splits by group.

2. **Roboflow's own train/valid/test folders leak.** A direct check of
   `EDF.v1i.multiclass.zip` found **266 of 288 source clips have frames in
   more than one of Roboflow's own splits** -- see
   `image_classifier/reports/track_c_results.md` for the exact numbers.
   Frames from the same fall event are highly correlated, so Roboflow's
   provided split was discarded entirely and rebuilt by clip group, same as
   everywhere else in this project.

If you extend this project with more data, keep grouping by source clip
(or camera-pair) before splitting -- it's the difference between a real F1
number and an inflated one.

## Track A -- the report's architecture (`system/`)

```
system/
  config.yaml                   # every threshold, calibrated -- read the comments
  Video_Capture_Module.py       # camera/video source
  Pose_Estimation_Module.py     # YOLOv8-Pose (pretrained, not trained)
  Analysis_Module.py            # BBAR + Temporal Velocity
  Decision_Alert_Module.py      # rule-based decision + snapshot + LINE stub
  Database_Module.py            # SQLite event log + CSV export
  main.py                       # live entry point
  evaluate.py                   # reproduces the F1=0.826 number end-to-end
  extract_pose_features.py      # calibration tooling (feature extraction)
  calibrate_thresholds.py       # calibration tooling (threshold search)
  models/yolov8n-pose.pt        # pretrained weights (already downloaded)
  reports/                      # every finding below, in detail
```

Run it:
```
pip install -r system/requirements.txt
cd system
python main.py                          # opens your webcam
python main.py --source ../dataset_vedio/fall/fall-01-cam0.mp4 --no-display   # test on a file
python evaluate.py                       # re-run the full 290-clip evaluation (~15-20 min on CPU)
```

Five findings worth reading before touching this code, each with its own
report:
- **`reports/why_no_pose_training.md`** -- why YOLOv8-Pose is used exactly
  as downloaded, and the measured reasoning for not fine-tuning it despite
  having COCO-format pose data (`EFD.v1i.coco.zip`) available to do so.
- **`reports/why_no_forced_resize.md`** -- the dataset mixes 640x240,
  320x240 and 320x180 clips; an earlier version of `Video_Capture_Module`
  force-resized every frame to 640x480, which stretched all of them and
  silently corrupted BBAR (a width/height ratio!). Fixed; Recall went from
  0.64 to 0.79 as a direct result.
- **`reports/ablation_conf_threshold_0.5.md`** -- the report's example
  `conf=0.5` was measured directly and found to drop real falls at the
  exact moment they matter (a prone body is a pose the pretrained detector
  is less confident about); shipped value is 0.35.
- **`reports/calibration_comparison.txt`** -- the full 5-way comparison
  (BBAR alone / Velocity alone / BBAR+Persistence / BBAR+Velocity /
  all three) that `decision.mode="strict"` (BBAR+Velocity) was chosen from.
  This is the "compare and evaluate various criteria" step the report's
  abstract promises, with real numbers.
- **`reports/evaluation_report.md`** -- the final, from-scratch confirmation
  run through the actual shipped modules (not a side calibration script).

## Track B -- CNN clip classifier (`cnn_classifier/`)

Pre-existed as a half-built idea (`dataset.py`/`model.py`/`train.py`) but
could not run at all: it imported a `cvat_common` module that did not exist
anywhere in the project, pointed at a `data/raw/` folder that was never
created, and had no script to extract frames or build a split. All fixed;
see `cnn_classifier/reports/cnn_track_timing.md` for the full list and the
measured (not estimated) training cost.

```
pip install -r cnn_classifier/requirements.txt
cd cnn_classifier
python extract_clip_frames.py
python split_dataset.py
python train.py --backbone yolov8n --epochs 8      # ~2 minutes on CPU
python test_model.py --backbone yolov8n --checkpoint checkpoints/best_model_yolov8n.pt
```

## Track C -- single-frame classifier on your prepared dataset (`image_classifier/`)

Uses `EDF.v1i.multiclass.zip` directly, as prepared. See "no-leakage
splitting" above for why its split isn't Roboflow's own.

```
pip install -r image_classifier/requirements.txt
cd image_classifier
python build_dataset.py --zip ../EDF.v1i.multiclass.zip
python train.py --epochs 1        # ~5 minutes on CPU; already clears F1>0.8
python evaluate.py --weights runs/classify/fall_classifier/weights/best.pt
```

A ready-trained checkpoint is also included at
`image_classifier/weights/fall_frame_classifier.pt` (the one the 0.813 F1
above was measured from) if you'd rather not retrain it.

## Other files at the project root

- `check_dataset_balance.py`, `datachecking.py` -- pre-existing utility
  scripts, path bug fixed (`data/raw/` -> `dataset_vedio/`).
- `dataset_vedio/` -- your Le2i + UR Fall Detection clips (untouched).
- `EDF.v1i.multiclass.zip`, `EDF2.v1i.coco.zip`, `EFD.v1i.coco.zip` --
  your Roboflow exports (untouched). `EFD.v1i.coco.zip` in particular has
  full 17-keypoint pose annotations tagged fall/non-fall per frame; it
  wasn't used for training (see `why_no_pose_training.md`) but is a
  genuinely useful asset if this project is extended later (e.g. to
  measure keypoint accuracy directly, or to try fine-tuning if the
  deployment camera ends up with a very unusual angle pretrained weights
  struggle with).
