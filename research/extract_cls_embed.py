"""Frozen YOLOv8n-cls embeddings (Track B's linear-probe backbone) for every
frame sampled at 9 Hz -- lets the hybrid pool any time window without
re-decoding video. UR-Fall frames are cropped to the RGB half (bug fix)."""
import glob, os, sys, pickle, time
import cv2, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "cnn_classifier")); os.chdir(os.path.join(ROOT, "cnn_classifier"))
from model import YoloClsBackbone
torch.set_num_threads(4)
bb = YoloClsBackbone("yolov8n-cls.pt").eval()
OUT = os.path.join(HERE, "cache", "cls"); os.makedirs(OUT, exist_ok=True)
SIZE = 224
clips = [(os.path.splitext(os.path.basename(f))[0], f) for lab in ["fall", "non-fall"]
         for f in sorted(glob.glob(os.path.join(ROOT, "dataset_vedio", lab, "*.mp4")))]
t0 = time.time()
for n, (name, path) in enumerate(clips):
    o = os.path.join(OUT, name + ".npz")
    if os.path.exists(o): continue
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; step = max(1, round(fps / 9.0))
    ts, ims = [], []; idx = 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if idx % step == 0:
            if fr.shape[1] == 640 and fr.shape[0] == 240: fr = fr[:, 320:]
            im = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (SIZE, SIZE)).astype(np.float32) / 255.0
            ims.append(im.transpose(2, 0, 1)); ts.append(idx / fps)
        idx += 1
    with torch.no_grad():
        E = torch.cat([bb(torch.from_numpy(np.stack(ims[i:i + 64]))) for i in range(0, len(ims), 64)]).numpy()
    np.savez_compressed(o, t=np.array(ts), e=E.astype(np.float16))
    if n % 25 == 0: print(n, name, f"{time.time()-t0:.0f}s", flush=True)
print("done", time.time() - t0)
