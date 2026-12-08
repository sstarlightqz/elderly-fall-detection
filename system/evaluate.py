"""
evaluate.py -- ทดสอบระบบทั้งชุด (chapter 5.4.3: "นำชุดข้อมูลทดสอบมาตรฐาน
Le2i และ UR Fall Detection ป้อนเข้าสู่ระบบ เพื่อทดสอบความสามารถในการตรวจจับ
การล้ม อัตราความแม่นยำ (Accuracy) และอัตราการแจ้งเตือนผิดพลาด (False
Positives)")

รันโมดูลจริงที่ใช้งานจริงทั้งหมด (Video_Capture -> Pose_Estimation ->
Analysis -> Decision_Alert) กับวิดีโอทุกคลิปในชุดข้อมูล ไม่ใช่สคริปต์
คาลิเบรตแยกต่างหาก -- นี่คือสิ่งที่พิสูจน์ว่า "ระบบที่จะส่งมอบจริง" ทำงานได้
ตามที่รายงานอ้าง ไม่ใช่แค่ตัวเลขจากการทดลองแยกส่วน

ใช้กลุ่ม (group) เดียวกับตอนคาลิเบรต (ผูก camera-view คู่ของ UR Fall
fall-XX-cam0/cam1 ไว้ด้วยกัน) แล้วรายงานผลบน "held-out test split" เท่านั้น
เพื่อไม่ให้ตัวเลขดูดีเกินจริงจากธรณีประตูที่ over-fit กับข้อมูลเดียวกัน
"""
import argparse
import csv
import glob
import os
import random
import time

import cv2
import yaml

from Analysis_Module import AnalysisModule
from Decision_Alert_Module import DecisionAlertModule
from Pose_Estimation_Module import PoseEstimationModule

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("EFD_VIDEO_ROOT", os.path.join(HERE, "..", "dataset_vedio"))
OUT_PATH = os.path.join(HERE, "reports", "evaluation_progress.csv")


def group_id(clip_name):
    if "-cam" in clip_name:
        return clip_name.rsplit("-cam", 1)[0]
    return clip_name


def already_done():
    done = {}
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done[row["clip"]] = row
    return done


def rgb_view(frame):
    """UR Fall Detection clips are stored as ONE 640x240 frame = [depth map |
    RGB] side by side. Running pose on the whole thing let YOLO lock onto the
    depth silhouette in ~35-40% of UR samples (and skewed cx/cy). Keep only the
    RGB half -- this is what a real single RGB camera would see.
    Le2i clips (320x240 / 320x180) are untouched."""
    h, w = frame.shape[:2]
    if w == 640 and h == 240:
        return frame[:, 320:]
    return frame


def run_clip(path, label, pose, cfg):
    analysis = AnalysisModule()
    decision = DecisionAlertModule(cfg, on_event=None, camera_name="eval")
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps / cfg["video"]["target_sample_hz"]))

    idx = 0
    n_infer = 0
    predicted_fall = False
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            frame = rgb_view(frame)
            dets = pose.infer(frame)   # native resolution -- see Video_Capture_Module.read() docstring
            primary = dets[0] if dets else None
            frame_h, frame_w = frame.shape[:2]
            t = idx / fps
            result = analysis.analyze(primary, frame_w, frame_h, t=t)
            event = decision.process(result, analysis.track, frame=None)
            n_infer += 1
            if event is not None:
                predicted_fall = True
        idx += 1
    cap.release()
    elapsed = time.time() - t0
    infer_fps = n_infer / elapsed if elapsed > 0 else 0.0
    return predicted_fall, infer_fps


def metrics(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    fpr = fp / max(1, fp + tn)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=acc, precision=prec, recall=rec, f1=f1, fpr=fpr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300, help="max NEW clips to process this run (resumable)")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    os.makedirs("./reports", exist_ok=True)

    pose = PoseEstimationModule(cfg["model"]["weights_path"], cfg["model"]["conf_threshold"],
                                 cfg["model"]["imgsz"], cfg["model"]["device"])

    clips = []
    for label in ["fall", "non-fall"]:
        for f in sorted(glob.glob(os.path.join(DATA_ROOT, label, "*.mp4"))):
            clips.append((os.path.splitext(os.path.basename(f))[0], label, f))

    done = already_done()
    todo = [c for c in clips if c[0] not in done][: args.limit]
    print(f"{len(done)} already evaluated, {len(clips) - len(done) - len(todo)} left after this batch, "
          f"running {len(todo)} now")

    write_header = not os.path.exists(OUT_PATH)
    with open(OUT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["clip", "label", "predicted", "infer_fps"])
        if write_header:
            writer.writeheader()
        for clip_name, label, path in todo:
            predicted, infer_fps = run_clip(path, label, pose, cfg)
            writer.writerow({"clip": clip_name, "label": label,
                              "predicted": int(predicted), "infer_fps": round(infer_fps, 2)})
            f.flush()
            print(f"  [{clip_name}] label={label} predicted={'fall' if predicted else 'non-fall'} "
                  f"infer_fps={infer_fps:.1f}")

    # ---- final report, once everything is done ----
    all_rows = already_done()
    if len(all_rows) < len(clips):
        print(f"\n{len(all_rows)}/{len(clips)} clips done so far -- run again to continue.")
        return

    random.seed(42)
    groups = sorted(set(group_id(c) for c in all_rows))
    random.shuffle(groups)
    test_groups = set(groups[: max(1, int(len(groups) * 0.3))])

    y_true, y_pred, fps_list = [], [], []
    for clip, row in all_rows.items():
        if group_id(clip) not in test_groups:
            continue
        y_true.append(1 if row["label"] == "fall" else 0)
        y_pred.append(int(row["predicted"]))
        fps_list.append(float(row["infer_fps"]))

    m = metrics(y_true, y_pred)
    avg_fps = sum(fps_list) / len(fps_list) if fps_list else 0.0

    report = [
        "# EFD -- Evaluation Report (chapter 5.4.3)",
        "",
        f"Total clips: {len(all_rows)} (Le2i + UR Fall Detection, held-out test split: {len(y_true)} clips)",
        f"Decision mode: {cfg['decision']['mode']}  |  bbar_threshold={cfg['decision']['bbar_threshold']}  "
        f"velocity_threshold={cfg['decision']['velocity_threshold']}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Accuracy | {m['accuracy']:.3f} |",
        f"| Precision | {m['precision']:.3f} |",
        f"| Recall | {m['recall']:.3f} |",
        f"| F1-score | {m['f1']:.3f} |",
        f"| False Positive Rate | {m['fpr']:.3f} |",
        f"| Avg. pose-inference FPS (CPU) | {avg_fps:.1f} |",
        f"| TP / FP / FN / TN | {m['tp']} / {m['fp']} / {m['fn']} / {m['tn']} |",
        "",
    ]
    with open("./reports/evaluation_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print("\n".join(report))
    print("saved to reports/evaluation_report.md")


if __name__ == "__main__":
    main()
