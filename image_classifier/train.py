"""
train.py -- trains the single-frame fall/non-fall classifier on the
leakage-safe dataset build_dataset.py produces.

Usage:
    python build_dataset.py
    python train.py --epochs 3
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./imgcls")
    ap.add_argument("--model", default="yolov8n-cls.pt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz,
                 batch=args.batch, device=args.device, project="runs/classify", name="fall_classifier")


if __name__ == "__main__":
    main()
