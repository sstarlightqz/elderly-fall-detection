import os, sys, glob, csv, time, argparse
import cv2
import numpy as np
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("EFD_VIDEO_ROOT", os.path.join(HERE, "..", "dataset_vedio"))
OUT_CSV = os.path.join(HERE, "reports", "frame_features.csv")
MODEL_PATH = os.path.join(HERE, "models", "yolov8n-pose.pt")
TARGET_SAMPLE_HZ = 9.0   # ~9 samples/sec is plenty to resolve fall dynamics (falls take ~0.3-0.8s)
IMGSZ = 320   # matches config.yaml model.imgsz exactly -- calibration must match production 1:1

FIELDS = ["clip", "label", "frame_idx", "t_sec", "fps", "det_conf",
          "bbox_x", "bbox_y", "bbox_w", "bbox_h", "bbar",
          "cx_norm", "cy_norm", "frame_w", "frame_h", "num_kp_visible"]


def already_done_clips(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add(row["clip"])
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40, help="max number of NEW clips to process this run")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    done = already_done_clips(OUT_CSV)
    write_header = not os.path.exists(OUT_CSV)

    model = YOLO(MODEL_PATH)

    clips = []
    for label in ["fall", "non-fall"]:
        for f in sorted(glob.glob(os.path.join(DATA_ROOT, label, "*.mp4"))):
            clip_name = os.path.splitext(os.path.basename(f))[0]
            if clip_name in done:
                continue
            clips.append((clip_name, label, f))

    todo = clips[: args.limit]
    print(f"already done: {len(done)} | remaining after this run's batch: {len(clips) - len(todo)} | "
          f"processing now: {len(todo)}")

    t0 = time.time()
    with open(OUT_CSV, "a", newline="", encoding="utf-8") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()

        for clip_name, label, path in todo:
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            step = max(1, round(fps / TARGET_SAMPLE_HZ))
            # UR Fall clips = [depth | RGB] in one 640x240 frame: keep the RGB half only
            # (see evaluate.rgb_view). Without this YOLO often detects the depth silhouette.
            ur_composite = (frame_w == 640 and frame_h == 240)
            if ur_composite:
                frame_w = 320

            idx = 0
            rows = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if idx % step == 0:
                    if ur_composite:
                        frame = frame[:, 320:]
                    res = model.predict(frame, imgsz=IMGSZ, conf=0.35, verbose=False, device="cpu")[0]
                    if res.boxes is not None and len(res.boxes) > 0:
                        # pick the largest-area detection (most likely the primary subject)
                        boxes_xywh = res.boxes.xywh.cpu().numpy()  # cx,cy,w,h absolute px
                        confs = res.boxes.conf.cpu().numpy()
                        areas = boxes_xywh[:, 2] * boxes_xywh[:, 3]
                        best = int(np.argmax(areas))
                        cx, cy, w, h = boxes_xywh[best]
                        bbar = float(w / h) if h > 0 else 0.0
                        conf = float(confs[best])
                        num_kp_vis = 0
                        if res.keypoints is not None and res.keypoints.conf is not None:
                            kp_conf = res.keypoints.conf.cpu().numpy()
                            if best < len(kp_conf):
                                num_kp_vis = int((kp_conf[best] > 0.5).sum())
                        rows.append({
                            "clip": clip_name, "label": label, "frame_idx": idx,
                            "t_sec": round(idx / fps, 4), "fps": fps, "det_conf": round(conf, 4),
                            "bbox_x": round(float(cx - w / 2), 2), "bbox_y": round(float(cy - h / 2), 2),
                            "bbox_w": round(float(w), 2), "bbox_h": round(float(h), 2),
                            "bbar": round(bbar, 4),
                            "cx_norm": round(float(cx / frame_w), 4) if frame_w else 0.0,
                            "cy_norm": round(float(cy / frame_h), 4) if frame_h else 0.0,
                            "frame_w": frame_w, "frame_h": frame_h, "num_kp_visible": num_kp_vis,
                        })
                    else:
                        rows.append({
                            "clip": clip_name, "label": label, "frame_idx": idx,
                            "t_sec": round(idx / fps, 4), "fps": fps, "det_conf": 0.0,
                            "bbox_x": "", "bbox_y": "", "bbox_w": "", "bbox_h": "", "bbar": "",
                            "cx_norm": "", "cy_norm": "", "frame_w": frame_w, "frame_h": frame_h,
                            "num_kp_visible": 0,
                        })
                idx += 1
            cap.release()
            for r in rows:
                writer.writerow(r)
            out_f.flush()
            print(f"  [{clip_name}] label={label} frames_sampled={len(rows)} step={step} fps={fps:.1f} "
                  f"elapsed={time.time()-t0:.0f}s")

    print(f"batch done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
