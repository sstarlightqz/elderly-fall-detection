"""
evaluate.py -- Accuracy/Precision/Recall/F1 for the single-frame classifier
on the held-out (leakage-safe) test split build_dataset.py produced.

Usage:
    python evaluate.py --weights weights/fall_frame_classifier.pt --data ./imgcls
"""
import argparse
import glob

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/fall_frame_classifier.pt")
    ap.add_argument("--data", default="./imgcls")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model = YOLO(args.weights)
    names = model.names  # {0: 'fall', 1: 'non-fall'} or similar -- read, don't assume

    tp = fp = fn = tn = 0
    for label in ["fall", "non-fall"]:
        files = glob.glob(f"{args.data}/test/{label}/*.jpg")
        if not files:
            continue
        results = model.predict(files, imgsz=224, device=args.device, verbose=False, batch=64)
        for r in results:
            pred_label = names[int(r.probs.top1)]
            true_fall, pred_fall = (label == "fall"), (pred_label == "fall")
            if true_fall and pred_fall: tp += 1
            elif not true_fall and pred_fall: fp += 1
            elif true_fall and not pred_fall: fn += 1
            else: tn += 1

    acc = (tp + tn) / max(1, tp + fp + fn + tn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"Accuracy={acc:.3f} Precision={prec:.3f} Recall={rec:.3f} F1={f1:.3f}")


if __name__ == "__main__":
    main()
