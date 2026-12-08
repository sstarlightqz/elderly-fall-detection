"""R2: learned decision stage on top of YOLOv8-Pose (skeleton + BBAR + velocity
features), real-time compatible.

At every sampled frame t we compute a small feature vector from the last
~1.5 s of the primary person's track. The clip-level / alert feature is the
RUNNING MAXIMUM of each feature up to t, and the classifier is a gradient
boosted model with monotone-increasing constraints -- so the alert
probability can only rise over time, and "first t with p >= thr" is a valid
online alert time. Training uses only clip labels (no frame annotation)."""
import math
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from common import *

FEATS = ["bbar", "torso", "desc_cy_body_0.6", "desc_cy_body_1.0", "desc_top_body_1.0",
         "desc_cy_frame_0.6", "desc_into_lying", "height_drop", "head_drop", "lying_ratio_1s",
         "torso_change_1s"]

def per_frame(d):
    """Rows of (t, bbar, torso, top, cy, h, head_y) for frames with a detection."""
    out = []
    for f in d["frames"]:
        if not f["dets"]:
            continue
        g = f["dets"][0]; cx, cy, w, h = [float(v) for v in g["bbox"]]
        torso, head = np.nan, np.nan
        if g["kxy"] is not None and g["kc"] is not None:
            k, c = g["kxy"], g["kc"]
            if min(c[5], c[6], c[11], c[12]) >= 0.3:
                dx, dy = (k[11] + k[12]) / 2 - (k[5] + k[6]) / 2
                torso = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))
            hv = [k[i][1] for i in range(5) if c[i] >= 0.3]
            if hv:
                head = float(np.mean(hv))
        H = d["H"]
        out.append((f["t"], w / h if h > 0 else 0.0, torso, (cy - h / 2) / H, cy / H, h / H,
                    head / H if not np.isnan(head) else np.nan))
    return np.array(out, dtype=float).reshape(-1, 7)

def _desc(t, s, ref, j, L):
    i0 = np.searchsorted(t, t[j] - L); best = 0.0
    for i in range(i0, j):
        dt = t[j] - t[i]
        if dt > 0 and not np.isnan(s[i]) and not np.isnan(s[j]) and ref[i] > 0.05:
            best = max(best, (s[j] - s[i]) / ref[i] / dt)
    return best

def stream(d):
    """(times, X_running_max) -- one row per detected frame."""
    P = per_frame(d)
    if len(P) == 0:
        return np.zeros(0), np.zeros((0, len(FEATS)))
    t, bb, tor, top, cy, hh, head = P.T
    ones = np.ones_like(hh)
    X = []
    for j in range(len(P)):
        lying = bb[j] >= 0.8 or (not np.isnan(tor[j]) and tor[j] >= 60)
        dcb06 = _desc(t, cy, hh, j, 0.6)
        i2 = np.searchsorted(t, t[j] - 2.0)
        hmax = hh[i2:j + 1].max()
        i1 = np.searchsorted(t, t[j] - 1.0)
        lr = np.mean([(bb[k] >= 0.8) or (not np.isnan(tor[k]) and tor[k] >= 60) for k in range(i1, j + 1)])
        tw = tor[i1:j + 1]; tw = tw[~np.isnan(tw)]
        X.append([bb[j], 0 if np.isnan(tor[j]) else tor[j], dcb06, _desc(t, cy, hh, j, 1.0),
                  _desc(t, top, hh, j, 1.0), _desc(t, cy, ones, j, 0.6), dcb06 if lying else 0.0,
                  1 - hh[j] / hmax if hmax > 0 else 0, _desc(t, head, hh, j, 1.0), lr,
                  (tw.max() - tw.min()) if len(tw) > 1 else 0])
    X = np.maximum.accumulate(np.array(X), axis=0)
    return t, X

def clip_vec(st):
    t, X = st
    return X[-1] if len(X) else np.zeros(len(FEATS))

def make_model(kind="gbm"):
    if kind == "gbm":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                              min_samples_leaf=8, l2_regularization=1.0,
                                              monotonic_cst=[1] * len(FEATS), random_state=0)
    return LogisticRegression(C=1.0, max_iter=2000)

def first_alert(model, st, thr):
    t, X = st
    if len(X) == 0:
        return None
    p = model.predict_proba(X)[:, 1]
    hit = np.nonzero(p >= thr)[0]
    return t[hit[0]] if len(hit) else None
