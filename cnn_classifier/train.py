import argparse
import os
import csv
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ClipDataset, LABEL_TO_IDX, SPLIT_PATH, load_split
from model import ClipClassifier

CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")


def compute_class_weights_from_rows(rows):
    """Inverse-frequency weights, to counter class imbalance."""
    counts = {"non-fall": 0, "fall": 0}
    for row in rows:
        counts[row["label"]] += 1

    total = sum(counts.values())
    num_classes = len(counts)
    weights = [0.0, 0.0]
    for label, idx in LABEL_TO_IDX.items():
        weights[idx] = total / (num_classes * max(counts[label], 1))
    return torch.tensor(weights, dtype=torch.float32)


def compute_class_weights(split_name="train"):
    counts = {"non-fall": 0, "fall": 0}
    with open(SPLIT_PATH, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["split"] == split_name:
                counts[row["label"]] += 1
    total = sum(counts.values())
    num_classes = len(counts)
    weights = [0.0, 0.0]
    for label, idx in LABEL_TO_IDX.items():
        weights[idx] = total / (num_classes * max(counts[label], 1))
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer, device, train_mode, max_grad_norm=1.0):
    model.train(train_mode)
    total_loss = 0.0
    correct = 0
    total = 0

    torch.set_grad_enabled(train_mode)
    for clips, labels in loader:
        clips, labels = clips.to(device), labels.to(device)

        if train_mode:
            optimizer.zero_grad()

        outputs = model(clips)
        loss = criterion(outputs, labels)

        if train_mode:
            loss.backward()
            # caps how much a single bad/outlier batch can swing the weights
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def train_model(train_rows, val_rows, *, backbone="mobilenet", epochs=8, batch_size=8,
                 backbone_lr=1e-5, head_lr=1e-3, freeze_ratio=1.0, num_workers=0,
                 device=None, checkpoint_path=None, verbose=True, log_prefix=""):
    """Trains one model and returns (model_with_best_weights_loaded, best_val_acc).
    Shared by main() (CLI single-run) and cross_validate.py (k-fold rotations).

    Defaults changed from the original version of this file:
      backbone: resnet18 -> mobilenet (~3x fewer FLOPs; resnet18 is still a
                valid --backbone choice)
      freeze_ratio: 0.67 -> 1.0 (linear-probe: freeze the WHOLE backbone,
                train only the classifier head)
    On the 2-CPU-core / no-GPU sandbox this project was developed on, a
    partially-unfrozen ResNet18 (the old defaults) took several minutes PER
    EPOCH -- i.e. hours for a full run, for a validation-accuracy gain over
    the frozen linear-probe setup that did not hold up on the held-out test
    split (a few hundred video clips is not enough data to safely fine-tune
    a multi-million-parameter CNN backbone from anyway -- it overfits long
    before it generalizes better). See reports/cnn_track_timing.md for the
    measured per-epoch times this recommendation is based on.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = ClipDataset(rows=train_rows, augment=True)
    val_ds = ClipDataset(rows=val_rows, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = ClipClassifier(backbone_name=backbone, num_classes=2, pretrained=True,
                            freeze_ratio=freeze_ratio).to(device)

    class_weights = compute_class_weights_from_rows(train_rows).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam([
        {"params": model.backbone_trainable_parameters(), "lr": backbone_lr},
        {"params": model.classifier.parameters(), "lr": head_lr},
    ])

    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train_mode=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train_mode=False)
        epoch_sec = time.time() - t0

        if verbose:
            print(f"{log_prefix}epoch {epoch}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.3f} "
                  f"| val loss {val_loss:.4f} acc {val_acc:.3f} | {epoch_sec:.1f}s/epoch")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if checkpoint_path:
                torch.save(best_state, checkpoint_path)
                if verbose:
                    print(f"{log_prefix}  -> บันทึก best model ใหม่ (val acc {val_acc:.3f}) ที่ {checkpoint_path}")

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_val_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="mobilenet",
                         choices=["resnet18", "mobilenet", "yolov8n", "yolo11n"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--freeze-ratio", type=float, default=1.0,
                         help="fraction of the backbone's early stages to freeze "
                              "(1.0 = linear probe / fastest on CPU, 0 = fine-tune everything)")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    best_model_path = os.path.join(CHECKPOINT_DIR, f"best_model_{args.backbone}.pt")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"ใช้ device: {device}")

    train_rows = load_split("train")
    val_rows = load_split("val")
    print(f"train: {len(train_rows)} คลิป, val: {len(val_rows)} คลิป")

    t0 = time.time()
    _, best_val_acc = train_model(
        train_rows, val_rows,
        backbone=args.backbone, epochs=args.epochs, batch_size=args.batch_size,
        backbone_lr=args.backbone_lr, head_lr=args.head_lr, freeze_ratio=args.freeze_ratio,
        num_workers=args.num_workers, device=device, checkpoint_path=best_model_path,
    )

    print(f"\nเทรนเสร็จ best val acc = {best_val_acc:.3f} (รวมเวลา {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
