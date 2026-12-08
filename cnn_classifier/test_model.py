"""Evaluates a trained checkpoint on the held-out TEST split (never touched
during training or hyperparameter selection) -- Accuracy/Precision/Recall/F1,
for a fair comparison against the rule-based system's own held-out numbers."""
import argparse

import torch
from torch.utils.data import DataLoader

from dataset import ClipDataset, load_split
from model import ClipClassifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenet")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ClipClassifier(backbone_name=args.backbone, num_classes=2, pretrained=False, freeze_ratio=0)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device).eval()

    rows = load_split(args.split)
    loader = DataLoader(ClipDataset(rows=rows, augment=False), batch_size=8, shuffle=False)

    tp = fp = fn = tn = 0
    with torch.no_grad():
        for clips, labels in loader:
            clips, labels = clips.to(device), labels.to(device)
            preds = model(clips).argmax(dim=1)
            for p, y in zip(preds.tolist(), labels.tolist()):
                if y == 1 and p == 1: tp += 1
                elif y == 0 and p == 1: fp += 1
                elif y == 1 and p == 0: fn += 1
                else: tn += 1

    acc = (tp + tn) / max(1, tp + fp + fn + tn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    print(f"[{args.split}] n={len(rows)} TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"Accuracy={acc:.3f} Precision={prec:.3f} Recall={rec:.3f} F1={f1:.3f}")


if __name__ == "__main__":
    main()
