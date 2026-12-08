"""Item 5: Track B on the PERSON ONLY. For every 9 Hz frame with a detection
(pose_rgb cache), crop the primary person's box (+15% margin, square, black
pad), embed with the same frozen YOLOv8n-cls backbone. No background -> the
model cannot recognise the room."""
import glob, os, sys, pickle, time
import cv2, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "cnn_classifier")); cwd = os.getcwd(); os.chdir(os.path.join(ROOT, "cnn_classifier"))
from model import YoloClsBackbone
torch.set_num_threads(int(os.environ.get("EFD_THREADS", "4")))
bb = YoloClsBackbone("yolov8n-cls.pt").eval(); os.chdir(cwd)
OUT = os.path.join(HERE, "cache", "crop"); os.makedirs(OUT, exist_ok=True)
def crop(fr, b):
    cx, cy, w, h = b; s = max(w, h) * 1.15; x0, y0 = int(cx - s / 2), int(cy - s / 2); S = int(s)
    can = np.zeros((S, S, 3), np.uint8); H, W = fr.shape[:2]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + S), min(H, y0 + S)
    if xb > xa and yb > ya: can[ya - y0:yb - y0, xa - x0:xb - x0] = fr[ya:yb, xa:xb]
    return can
t0 = time.time()
for n, pk in enumerate(sorted(glob.glob(os.path.join(HERE, "cache", "pose_rgb", "*.pkl")))):
    d = pickle.load(open(pk, "rb")); o = os.path.join(OUT, d["clip"] + ".npz")
    if os.path.exists(o): continue
    want = {f["idx"]: f for f in d["frames"] if f["dets"]}
    path = glob.glob(os.path.join(ROOT, "dataset_vedio", "*", d["clip"] + ".mp4"))[0]
    cap = cv2.VideoCapture(path); idx = 0; ts, ims = [], []
    while True:
        ok, fr = cap.read()
        if not ok: break
        if idx in want:
            if fr.shape[1] == 640 and fr.shape[0] == 240: fr = fr[:, 320:]
            im = cv2.resize(cv2.cvtColor(crop(fr, want[idx]["dets"][0]["bbox"]), cv2.COLOR_BGR2RGB), (224, 224))
            ims.append(im.astype(np.float32).transpose(2, 0, 1) / 255.0); ts.append(want[idx]["t"])
        idx += 1
    if ims:
        with torch.no_grad():
            E = torch.cat([bb(torch.from_numpy(np.stack(ims[i:i + 64]))) for i in range(0, len(ims), 64)]).numpy()
    else:
        E = np.zeros((0, bb.feature_dim), np.float32)
    np.savez_compressed(o, t=np.array(ts), e=E.astype(np.float16))
    if n % 25 == 0: print(n, d["clip"], f"{time.time()-t0:.0f}s", flush=True)
print("done", time.time() - t0)
