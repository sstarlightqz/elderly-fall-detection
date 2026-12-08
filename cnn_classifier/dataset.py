import os
import csv
import random

from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

# NOTE: this used to import a `cvat_common` module for FRAMES_ROOT that did
# not exist anywhere in the project -- the whole pipeline was a hard
# ImportError before this fix. FRAMES_ROOT now just points at the frames/
# folder produced by extract_clip_frames.py, next to this file.
FRAMES_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frames")
SPLIT_PATH = os.path.join(FRAMES_ROOT, "split.csv")

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

LABEL_TO_IDX = {"non-fall": 0, "fall": 1}

# Process-global cache: clip_dir -> list of resized PIL Images (already decoded
# + resized to IMAGE_SIZE, pre-augmentation). The same clips get re-read
# every epoch -- caching decoded frames in RAM means the expensive
# read+decode+resize happens at most once per clip for the whole process, no
# matter how many epochs reuse it. Only works with num_workers=0 (each
# DataLoader worker is a separate process with its own memory, so a worker's
# cache wouldn't be shared or persist).
_frame_cache = {}


def clear_frame_cache():
    _frame_cache.clear()


def load_split(split_name):
    if not os.path.exists(SPLIT_PATH):
        raise SystemExit(f"ไม่พบไฟล์: {SPLIT_PATH} (รัน extract_clip_frames.py แล้ว split_dataset.py ก่อน)")

    rows = []
    with open(SPLIT_PATH, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["split"] == split_name:
                rows.append(row)
    return rows


class ClipDataset(Dataset):
    """One item = one clip: FRAMES_PER_CLIP RGB frames -> tensor (T, C, H, W) + label."""

    def __init__(self, split_name=None, augment=False, rows=None):
        """Either pass split_name (reads that split from split.csv, the normal
        train/val/test workflow) or pass rows directly -- a list of dicts with
        'label' and 'clip_name' keys (used by cross_validate.py, which builds
        rows per fold-rotation instead of from a fixed split.csv)."""
        if rows is not None:
            self.rows = rows
        elif split_name is not None:
            self.rows = load_split(split_name)
        else:
            raise ValueError("must pass either split_name or rows")
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def _clip_dir(self, row):
        return os.path.join(FRAMES_ROOT, row["label"], row["clip_name"])

    def _load_frames(self, clip_dir):
        cached = _frame_cache.get(clip_dir)
        if cached is not None:
            return cached

        filenames = sorted(f for f in os.listdir(clip_dir) if f.endswith(".jpg"))
        frames = [
            Image.open(os.path.join(clip_dir, f)).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
            for f in filenames
        ]
        _frame_cache[clip_dir] = frames
        return frames

    def _transform_clip(self, frames):
        # decide augmentation params ONCE per clip, apply identically to every
        # frame -- augmenting each frame independently would break the motion
        # signal between frames
        do_flip = self.augment and random.random() < 0.5
        if self.augment:
            brightness = random.uniform(0.8, 1.2)
            contrast = random.uniform(0.8, 1.2)
        else:
            brightness = contrast = 1.0

        tensors = []
        for frame in frames:
            img = frame   # already resized to IMAGE_SIZE when cached in _load_frames
            if do_flip:
                img = TF.hflip(img)
            if self.augment:
                img = TF.adjust_brightness(img, brightness)
                img = TF.adjust_contrast(img, contrast)
            tensor = TF.to_tensor(img)
            tensor = TF.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)
            tensors.append(tensor)
        return torch.stack(tensors)   # (T, C, H, W)

    def __getitem__(self, index):
        row = self.rows[index]
        frames = self._load_frames(self._clip_dir(row))
        clip_tensor = self._transform_clip(frames)
        label = LABEL_TO_IDX[row["label"]]
        return clip_tensor, label
