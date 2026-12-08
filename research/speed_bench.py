"""Item 6: per-frame pose latency of each export format at imgsz 320 on real RGB frames."""
import glob, os, sys, time, json, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
from ultralytics import YOLO
paths = sorted(glob.glob(os.path.join(ROOT, "dataset_vedio", "*", "*.mp4")))[::25][:12]
frames = []
for p in paths:
    cap = cv2.VideoCapture(p)
    for _ in range(5):
        ok, fr = cap.read()
        if not ok: break
        if fr.shape[1] == 640 and fr.shape[0] == 240: fr = fr[:, 320:]
        frames.append(fr)
        for _ in range(9): cap.read()
models = {"pytorch": "export/yolov8n-pose.pt", "onnx": "export/yolov8n-pose.onnx",
          "openvino_fp32": "export/yolov8n-pose_openvino_model", "openvino_int8": "export/yolov8n-pose_int8_openvino_model"}
th = int(sys.argv[1]); os.environ["OMP_NUM_THREADS"] = str(th)
import torch; torch.set_num_threads(th)
out = {}
for k, m in models.items():
    y = YOLO(m, task="pose")
    for f in frames[:5]: y.predict(f, imgsz=320, conf=0.35, verbose=False)
    ts = []
    for f in frames:
        t = time.perf_counter(); y.predict(f, imgsz=320, conf=0.35, verbose=False); ts.append(time.perf_counter() - t)
    ts = np.array(ts) * 1000
    out[k] = {"median_ms": round(float(np.median(ts)), 1), "p90_ms": round(float(np.percentile(ts, 90)), 1), "fps": round(1000 / float(np.median(ts)), 1)}
    print(th, k, out[k], flush=True)
json.dump(out, open(f"speed_{th}t.json", "w"), indent=1)
