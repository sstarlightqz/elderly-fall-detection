# Track C: single-frame classifier on the prepared Roboflow dataset

This track uses `EDF.v1i.multiclass.zip` directly -- the multiclass export
already prepared and provided for this project -- rather than the raw
videos. It's the fastest of the three approaches to train, and it's a
distinct method from both the rule-based system (Track A: BBAR + Temporal
Velocity, zero training) and the video-clip CNN classifier (Track B: 8
frames/clip, temporal averaging).

## Data-leakage finding (important)

Before training anything, the dataset's own train/valid/test folders were
checked for leakage: **266 of 288 source clips have frames spread across
more than one of Roboflow's own splits** (e.g. `coffee_room_01-41` has
frames in `train`, `valid`, AND `test`). Frames from the same fall event
are highly correlated, so this would silently inflate any accuracy number
computed on Roboflow's provided split.

`build_dataset.py` throws that split away and rebuilds one by CLIP GROUP
instead (a UR-Fall trial's `cam0`/`cam1` camera pair is kept together, same
grouping rule used in Tracks A and B) -- 258 groups -> 180 train / 39 val /
39 test, so every frame (and every one of Roboflow's 3 augmented copies of
it) from a given clip lands entirely on one side.

It also drops 245 of 14,020 rows that fell into the noisy `"1"` /
`"Unlabeled"` / contradictory (`fall`+`Nfall` both flagged) categories,
keeping the clean `fall` / `Nfall` (renamed `non-fall`) rows only.

## Result

`yolov8n-cls`, 1 epoch, CPU, batch 64, on the resulting 9,829 train /
1,916 val images:

| Metric | Held-out TEST (2,030 images, 39 clip-groups never seen in training) |
|---|---|
| Accuracy | 0.932 |
| Precision | 0.808 |
| Recall | 0.819 |
| **F1-score** | **0.813** |

Training time: **~5 minutes** (1 epoch, single CPU core effectively used by
the dataloader). Clears the project's F1 > 0.8 bar on the first epoch, with
a genuinely held-out, leakage-safe split.

This is the class-imbalanced case of the three tracks (test set is 370
fall / 1,660 non-fall images -- individual video frames, not whole clips,
so a fall clip contributes many more non-fall frames than fall frames even
within itself), which makes the balanced precision/recall here a
reasonably strong result. More epochs were not run for this track (1 epoch
already cleared the bar; see the top-level README for where effort was
spent instead), but `train.py --epochs 3` (or more) is there to push it
further if useful -- each additional epoch costs roughly the same ~5
minutes on this hardware.

## Reproduce

```
python build_dataset.py --zip ../EDF.v1i.multiclass.zip --out ./imgcls
python train.py --epochs 1
python evaluate.py --weights runs/classify/fall_classifier/weights/best.pt
```
