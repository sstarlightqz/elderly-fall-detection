"""
build_dataset.py

Rebuilds a LEAKAGE-SAFE classification dataset from the user's own prepared
EDF.v1i.multiclass.zip (a Roboflow export: 14,020 frames pulled from the
Le2i/UR-Fall clips, hand-labeled fall / Nfall / Unlabeled / a stray "1"
class).

IMPORTANT FINDING -- Roboflow's own train/valid/test split leaks:
a direct check found 266 of 288 source clips have frames scattered across
MORE THAN ONE of Roboflow's own train/valid/test folders (before its 3x
augmentation even multiplies each frame further). Training or reporting
accuracy on Roboflow's provided split would silently overstate performance
-- frames from the same fall event are highly correlated, so seeing some of
a clip during training and being tested on the rest of the same clip is
leakage. This script re-splits by CLIP GROUP instead (matching the split
strategy used everywhere else in this project: a UR-Fall trial's cam0/cam1
pair is kept together), so every frame -- and every augmented copy of it --
from one clip ends up entirely on one side of the split.

Usage:
    python build_dataset.py --zip ../EDF.v1i.multiclass.zip --out ./imgcls
"""
import argparse
import csv
import io
import os
import random
import re
import shutil
import zipfile

KEEP_CLASSES = {"fall", "Nfall"}
RENAME = {"fall": "fall", "Nfall": "non-fall"}


def group_id(clip_name):
    if "-cam" in clip_name:
        return clip_name.rsplit("-cam", 1)[0]
    return clip_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="../EDF.v1i.multiclass.zip")
    ap.add_argument("--out", default="./imgcls")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    for c in ["fall", "non-fall"]:
        for split in ["train", "val", "test"]:
            os.makedirs(os.path.join(args.out, split, c), exist_ok=True)

    with zipfile.ZipFile(args.zip) as z:
        rows = []   # (roboflow_split, filename, label)
        for split in ["train", "valid", "test"]:
            with z.open(f"{split}/_classes.csv") as f:
                reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                header = next(reader)
                for row in reader:
                    vals = dict(zip(header[1:], row[1:]))
                    on = [k for k, v in vals.items() if v.strip() == "1"]
                    if len(on) == 1 and on[0] in KEEP_CLASSES:
                        rows.append((split, row[0], RENAME[on[0]]))

        clip_of = {}
        for _, filename, _ in rows:
            m = re.match(r"(.+?)_mp4-\d+_jpg\.rf\.", filename)
            clip_of[filename] = m.group(1) if m else filename

        groups = sorted(set(group_id(c) for c in clip_of.values()))
        random.shuffle(groups)
        n = len(groups)
        train_g = set(groups[: int(n * 0.7)])
        val_g = set(groups[int(n * 0.7): int(n * 0.85)])

        counts = {"train": {"fall": 0, "non-fall": 0}, "val": {"fall": 0, "non-fall": 0},
                  "test": {"fall": 0, "non-fall": 0}}
        for roboflow_split, filename, label in rows:
            g = group_id(clip_of[filename])
            split = "train" if g in train_g else ("val" if g in val_g else "test")
            with z.open(f"{roboflow_split}/{filename}") as src:
                out_path = os.path.join(args.out, split, label, filename)
                with open(out_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            counts[split][label] += 1

    print(f"clip groups: {n} (train={len(train_g)}, val={len(val_g)}, test={n - len(train_g) - len(val_g)})")
    for split, c in counts.items():
        print(f"  {split}: fall={c['fall']} non-fall={c['non-fall']}")


if __name__ == "__main__":
    main()
