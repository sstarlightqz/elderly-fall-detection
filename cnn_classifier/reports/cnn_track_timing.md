# CNN clip-classifier track: what was broken, what was fixed, and measured cost

## What was broken before this fix

`dataset.py` imported `import cvat_common as cc` and read `cc.FRAMES_ROOT`
from it. **No `cvat_common.py` file existed anywhere in the project** --
this was a hard `ImportError` the moment `train.py` or `dataset.py` was run.
Additionally:
- `main.py` / `datachecking.py` looked for videos under `data/raw/{fall,non-fall}`,
  but the actual videos live in `dataset_vedio/{fall,non-fall}` -- another
  dead path.
- There was no script anywhere that extracted per-clip frame folders (what
  `ClipDataset` reads from disk), and no `split.csv` generator, even though
  `dataset.py` said "run split_dataset.py first."

None of this could have run before today's fix, regardless of training time.

## What was added

- `extract_clip_frames.py` -- extracts 8 evenly-spaced frames per raw clip
  into `frames/<label>/<clip_name>/*.jpg`.
- `split_dataset.py` -- builds `frames/split.csv` with a **group-based**
  70/15/15 train/val/test split (a UR-Fall trial's `cam0`/`cam1` pair is
  always kept together, same rule used everywhere else in this project) so
  no clip's information leaks across the split.
- `dataset.py` -- fixed to compute `FRAMES_ROOT` locally instead of
  importing the missing module.
- `test_model.py` -- new, evaluates a checkpoint's Accuracy/Precision/
  Recall/F1 on the held-out test split.

## The training-time fix

`train.py`'s original defaults were `backbone="resnet18", freeze_ratio=0.67`
-- i.e. fine-tune the last third of a ResNet18 (11M parameters). Measured on
this project's CPU-only hardware (2 cores, no GPU), that configuration was
projected at several minutes per epoch; a realistic 8-10 epoch run would
have cost well over half an hour, for a backbone with ~30x more parameters
than the dataset (a few hundred short clips) can safely fine-tune without
overfitting anyway.

**Changed defaults:** `backbone="mobilenet"` (or `"yolov8n"`/`"yolo11n"`,
both much lighter than ResNet18) with `freeze_ratio=1.0` -- a linear probe:
the whole pretrained backbone stays frozen, only the final classifier head
trains. This is both the cheapest mode to train AND the most appropriate
one for a dataset this size.

## Measured, not estimated

Actually run on this project's hardware (`yolov8n` backbone, 8-frame clips,
batch size 8, CPU-only):

| Metric | Value |
|---|---|
| Time per epoch | ~15-19s |
| Total (8 epochs) | 122.7s (~2 minutes) |
| Best validation accuracy | 0.951 |
| **Held-out TEST set** (43 clips, never touched during training) | |
| Accuracy | 0.907 |
| Precision | 0.917 |
| Recall | 0.917 |
| **F1-score** | **0.917** |

This clears the project's F1 > 0.8 target with a wide margin, using a
leakage-safe (group-based) split, in about two minutes of CPU training --
the opposite of the "training time too high" failure mode this fix was
written to avoid. Caveat: the held-out test split is only 43 clips (the
whole labeled video dataset is 290 clips total, split three ways), so
treat the exact F1 figure as a solid signal rather than a precise number --
it would tighten with more labeled clips.

Run it yourself:
```
python extract_clip_frames.py
python split_dataset.py
python train.py --backbone yolov8n --epochs 8
python test_model.py --backbone yolov8n --checkpoint checkpoints/best_model_yolov8n.pt
```

Note: `resnet18`/`mobilenet` backbones pull their pretrained ImageNet
weights from `download.pytorch.org`; `yolov8n`/`yolo11n` pull theirs from
`github.com/ultralytics/assets` (already used elsewhere in this project).
If your network blocks the former, use a `yolov8n`/`yolo11n` backbone.
