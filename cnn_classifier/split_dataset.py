"""
split_dataset.py

Creates frames/split.csv (columns: split,label,clip_name) with a
GROUP-based train/val/test split so no clip's information leaks across
splits -- specifically, UR Fall's paired camera views of the same trial
(fall-01-cam0 / fall-01-cam1) are always kept in the same split, matching
the leakage-safe splitting used for the rule-based system's calibration
(see calibrate_thresholds.py / config.yaml comments).
"""
import argparse
import csv
import glob
import os
import random


def group_id(clip_name):
    if "-cam" in clip_name:
        return clip_name.rsplit("-cam", 1)[0]
    return clip_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-root", default="frames")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--val-frac", type=float, default=0.15)
    args = ap.parse_args()

    clips = []   # (label, clip_name)
    for label in ["fall", "non-fall"]:
        for d in sorted(glob.glob(os.path.join(args.frames_root, label, "*"))):
            if os.path.isdir(d) and os.listdir(d):
                clips.append((label, os.path.basename(d)))

    groups = sorted(set(group_id(c) for _, c in clips))
    random.Random(args.seed).shuffle(groups)

    n = len(groups)
    n_train = int(n * args.train_frac)
    n_val = int(n * args.val_frac)
    train_groups = set(groups[:n_train])
    val_groups = set(groups[n_train:n_train + n_val])
    # everything else -> test

    rows = []
    for label, clip_name in clips:
        g = group_id(clip_name)
        split = "train" if g in train_groups else ("val" if g in val_groups else "test")
        rows.append({"split": split, "label": label, "clip_name": clip_name})

    out_path = os.path.join(args.frames_root, "split.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "label", "clip_name"])
        writer.writeheader()
        writer.writerows(rows)

    counts = {}
    for r in rows:
        counts.setdefault(r["split"], {"fall": 0, "non-fall": 0})
        counts[r["split"]][r["label"]] += 1
    print(f"wrote {out_path} ({len(rows)} clips, {n} groups)")
    for split, c in counts.items():
        print(f"  {split}: fall={c['fall']} non-fall={c['non-fall']}")


if __name__ == "__main__":
    main()
