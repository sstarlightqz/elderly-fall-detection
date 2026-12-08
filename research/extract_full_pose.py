"""Run YOLOv8-Pose once over every clip at the production sample rate and
cache ALL detections (bbox, conf, 17 keypoints). Lets every R1/R2 experiment
replay the exact production pipeline without re-running the pose model."""
import glob, os, sys, pickle, time
from multiprocessing import Pool
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "cache", os.environ.get("EFD_CACHE", "pose"))
RGB_ONLY = os.environ.get("EFD_RGB_ONLY") == "1"   # UR-Fall: frame = [depth | RGB]; keep RGB half
HZ, IMGSZ, CONF = 9.0, 320, 0.35

def work(args):
    return _work(args)

def _work(args):
    name, label, path = args
    out = os.path.join(OUT, name + ".pkl")
    if os.path.exists(out):
        return name
    import torch; torch.set_num_threads(1)
    from ultralytics import YOLO
    global _m
    if "_m" not in globals():
        _m = YOLO(os.path.join(ROOT, "system", "models", "yolov8n-pose.pt"))
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps / HZ))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []; idx = 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if idx % step == 0:
            if RGB_ONLY and W == 640 and H == 240:
                fr = fr[:, 320:]
            r = _m.predict(fr, imgsz=IMGSZ, conf=CONF, device="cpu", verbose=False)[0]
            dets = []
            if r.boxes is not None and len(r.boxes):
                b = r.boxes.xywh.cpu().numpy(); c = r.boxes.conf.cpu().numpy()
                kxy = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None
                kc = r.keypoints.conf.cpu().numpy() if (r.keypoints is not None and r.keypoints.conf is not None) else None
                for i in range(len(b)):
                    dets.append(dict(bbox=b[i].astype(np.float32), conf=float(c[i]),
                                     kxy=None if kxy is None else kxy[i].astype(np.float32),
                                     kc=None if kc is None else kc[i].astype(np.float32)))
                dets.sort(key=lambda d: d["bbox"][2] * d["bbox"][3], reverse=True)
            frames.append(dict(idx=idx, t=idx / fps, dets=dets))
        idx += 1
    cap.release()
    if RGB_ONLY and W == 640 and H == 240: W = 320
    pickle.dump(dict(clip=name, label=label, fps=fps, W=W, H=H, step=step, n_frames=idx, frames=frames),
                open(out, "wb"))
    return name

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    clips = [(os.path.splitext(os.path.basename(f))[0], lab, f)
             for lab in ["fall", "non-fall"]
             for f in sorted(glob.glob(os.path.join(ROOT, "dataset_vedio", lab, "*.mp4")))]
    t0 = time.time()
    with Pool(4) as p:
        for i, n in enumerate(p.imap_unordered(work, clips)):
            if i % 20 == 0: print(i, n, f"{time.time()-t0:.0f}s", flush=True)
    print("done", len(clips), f"{time.time()-t0:.0f}s")
