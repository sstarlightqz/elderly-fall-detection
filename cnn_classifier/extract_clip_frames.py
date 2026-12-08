"""
extract_clip_frames.py

Extracts FRAMES_PER_CLIP evenly-spaced frames from every raw clip in
dataset_vedio/{fall,non-fall}/*.mp4 into frames/<label>/<clip_name>/*.jpg,
which is the on-disk layout dataset.py's ClipDataset expects.

This replaces the previously-missing preprocessing step of the CNN
clip-classifier track (train.py/model.py/dataset.py) -- that pipeline
imported a `cvat_common` module that did not exist anywhere in the project,
so it could not run at all before this fix.
"""
import argparse
import glob
import os

import cv2

FRAMES_PER_CLIP = 8   # keep this small: each extra frame multiplies training cost linearly


def extract_one(video_path, out_dir, n_frames):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return 0
    # evenly spaced frame indices spanning the whole clip, inclusive of both ends
    if total <= n_frames:
        indices = list(range(total))
    else:
        indices = [round(i * (total - 1) / (n_frames - 1)) for i in range(n_frames)]

    os.makedirs(out_dir, exist_ok=True)
    saved = 0
    idx = 0
    want = set(indices)
    order = {v: i for i, v in enumerate(indices)}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in want:
            out_path = os.path.join(out_dir, f"frame_{order[idx]:02d}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1
        idx += 1
    cap.release()
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-per-clip", type=int, default=FRAMES_PER_CLIP)
    ap.add_argument("--video-root", default="dataset_vedio")
    ap.add_argument("--out-root", default="frames")
    args = ap.parse_args()

    total_clips = 0
    for label in ["fall", "non-fall"]:
        for video_path in sorted(glob.glob(os.path.join(args.video_root, label, "*.mp4"))):
            clip_name = os.path.splitext(os.path.basename(video_path))[0]
            out_dir = os.path.join(args.out_root, label, clip_name)
            if os.path.exists(out_dir) and len(os.listdir(out_dir)) >= args.frames_per_clip:
                continue  # resumable
            n = extract_one(video_path, out_dir, args.frames_per_clip)
            total_clips += 1
            print(f"[{label}/{clip_name}] saved {n} frames")

    print(f"done: {total_clips} clips processed this run")


if __name__ == "__main__":
    main()
