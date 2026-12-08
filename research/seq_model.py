"""Item 7 (R2): learn directly from the keypoint sequence instead of
hand-made features. Causal dilated 1D-CNN over per-frame vectors
(17 keypoints normalised to the person box + box geometry + velocities),
per-time fall logit, clip score = max over time (multiple-instance learning,
clip labels only). Causal => usable online: alert at first t with p >= thr.
Augmentation: left/right mirror, scale jitter, random frame drop."""
import logging; logging.disable(50)
import torch, torch.nn as nn
from evaluate_all import *
torch.set_num_threads(2)
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

def raw_seq(d):
    """(T, 17, 3) keypoints (x, y, conf) in pixels + (T, 4) bbox + (T,) present."""
    T = len(d["frames"]); K = np.zeros((T, 17, 3), np.float32); B = np.zeros((T, 4), np.float32); M = np.zeros(T, np.float32)
    for i, f in enumerate(d["frames"]):
        if f["dets"]:
            g = f["dets"][0]; B[i] = g["bbox"]; M[i] = 1
            if g["kxy"] is not None: K[i, :, :2] = g["kxy"]; K[i, :, 2] = g["kc"] if g["kc"] is not None else 1
    return K, B, M, float(d["W"]), float(d["H"])

def featurize(K, B, M, W, H, flip=False, scale=1.0):
    K = K.copy(); B = B.copy()
    if flip:
        K = K[:, FLIP]; K[:, :, 0] = np.where(K[:, :, 2] > 0, W - K[:, :, 0], 0); B[:, 0] = np.where(M > 0, W - B[:, 0], 0)
    B[:, 2:] *= scale
    cx, cy, w, h = B.T; hs = np.maximum(h, 1)
    kx = (K[:, :, 0] - cx[:, None]) / hs[:, None]; ky = (K[:, :, 1] - cy[:, None]) / hs[:, None]
    kv = (K[:, :, 2] > 0.3).astype(np.float32); kx *= kv; ky *= kv
    geo = np.stack([w / hs, cy / H, h / H, (cy - h / 2) / H], 1)
    dgeo = np.vstack([np.zeros((1, 4)), np.diff(geo, axis=0)]) * 9.0   # per-second at 9 Hz
    X = np.concatenate([kx, ky, kv, geo, dgeo], 1) * M[:, None]
    return np.concatenate([X, M[:, None]], 1).astype(np.float32)

class Net(nn.Module):
    def __init__(self, d_in, ch=48):
        super().__init__()
        L = []; c = d_in
        for dil in [1, 2, 4, 8]:
            L += [nn.ConstantPad1d((4 * dil, 0), 0), nn.Conv1d(c, ch, 5, dilation=dil), nn.ReLU(), nn.Dropout(0.2)]; c = ch
        self.body = nn.Sequential(*L); self.head = nn.Conv1d(ch, 1, 1)
    def forward(self, x):                       # x (B, T, D)
        return self.head(self.body(x.transpose(1, 2))).squeeze(1)   # (B, T) logits

RAW = {c: raw_seq(data[c]) for c in clips}
D_IN = featurize(*RAW[clips[0]]).shape[1]

def train(tr, epochs=40, seed=0):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    net = Net(D_IN); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    for ep in range(epochs):
        net.train(); order = rng.permutation(tr)
        for i in range(0, len(order), 16):
            xs, ys = [], []
            for c in order[i:i + 16]:
                K, B, M, W, H = RAW[c]; M2 = M * (rng.rand(len(M)) > 0.1)
                xs.append(torch.from_numpy(featurize(K, B, M2, W, H, flip=rng.rand() < 0.5, scale=rng.uniform(0.9, 1.1))))
                ys.append(y[c])
            Tm = max(len(x) for x in xs); X = torch.zeros(len(xs), Tm, D_IN); mask = torch.zeros(len(xs), Tm)
            for k, x in enumerate(xs): X[k, :len(x)] = x; mask[k, :len(x)] = 1
            logit = net(X).masked_fill(mask == 0, -1e4).max(1).values
            loss = nn.functional.binary_cross_entropy_with_logits(logit, torch.tensor(ys, dtype=torch.float32))
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

def scores(net, cs):
    out = {}
    with torch.no_grad():
        for c in cs:
            x = torch.from_numpy(featurize(*RAW[c]))[None]; out[c] = torch.sigmoid(net(x)).numpy()[0]
    return out   # per-time probabilities

def fit_predict_seq(tr, te):
    net = train(tr); s_tr = scores(net, tr); s_te = scores(net, te)
    ptr = np.array([s_tr[c].max() for c in tr])
    th = max(np.linspace(0.2, 0.8, 25), key=lambda t: metrics([y[c] for c in tr], (ptr >= t).astype(int))["f1"])
    return {c: int(s_te[c].max() >= th) for c in te}

if __name__ == "__main__":
    tr, te = project_split(clips)
    p = fit_predict_seq(tr, te); print("split   seq_cnn ", fmt(metrics([y[c] for c in te], [p[c] for c in te])))
    P = {}
    for a, b in group_folds(5, 0): P.update(fit_predict_seq(a, b))
    print("CV5     seq_cnn ", fmt(metrics([y[c] for c in clips], [P[c] for c in clips])))
    scenes = ["office", "lecture_room_01", "coffee_room_02", "home_02", "urfall"]; P = {}
    for s in scenes:
        P.update(fit_predict_seq([c for c in clips if scene_id(c) != s], [c for c in clips if scene_id(c) == s]))
    tested = [c for c in clips if scene_id(c) in scenes]
    print("LOSO    seq_cnn ", fmt(metrics([y[c] for c in tested], [P[c] for c in tested])))
