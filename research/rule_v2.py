"""R1: improved decision logic, replayed on cached pose.

Per sampled frame we compute (primary = largest person, as in production):
  bbar      : bbox width / height (unchanged)
  torso     : angle of shoulder-mid -> hip-mid line from vertical, degrees
              (from keypoints; falls toward/away from the camera keep BBAR
              narrow but still tilt the torso in the image -- 6/11 test FNs)
  top, cy   : bbox top edge / centre, normalised
Descent velocity is measured gap-tolerantly: the largest downward drop of the
chosen signal between ANY two detections at most `L` seconds apart, divided by
their time gap -- so a fall during which YOLO loses the person for a few
frames is still seen as fast. Optionally normalised by the person's recent
upright height instead of the frame height (distance-invariant).

Fire when the body is in a lying posture (bbar >= b OR torso >= a) AND the
descent leading into it within L seconds was fast (>= v)."""
import itertools, json, math
from common import *

def frame_feats(d):
    rows = []
    for f in d["frames"]:
        if not f["dets"]:
            continue
        g = f["dets"][0]; cx, cy, w, h = [float(v) for v in g["bbox"]]
        torso = np.nan
        if g["kxy"] is not None and g["kc"] is not None:
            k, c = g["kxy"], g["kc"]
            if min(c[5], c[6], c[11], c[12]) >= 0.3:
                dx, dy = (k[11] + k[12]) / 2 - (k[5] + k[6]) / 2
                torso = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))
        rows.append((f["t"], w / h if h > 0 else 0, torso, (cy - h / 2) / d["H"], cy / d["H"], h / d["H"]))
    return np.array(rows, dtype=float).reshape(-1, 6)

def predict(F, b, a, v, L, sig="top", norm="body"):
    """Returns time of first alert or None. F from frame_feats."""
    if len(F) < 2:
        return None
    t, bb, tor, top, cy, hh = F.T
    s = top if sig == "top" else cy
    for j in range(1, len(F)):
        lying = bb[j] >= b or (a is not None and not np.isnan(tor[j]) and tor[j] >= a)
        if not lying:
            continue
        i0 = np.searchsorted(t, t[j] - L)
        best = 0.0
        for i in range(i0, j):
            dt = t[j] - t[i]
            if dt <= 0: continue
            ref = hh[i] if norm == "body" else 1.0      # height of the person BEFORE the drop
            if ref <= 0.05: continue
            best = max(best, (s[j] - s[i]) / ref / dt)
        if best >= v:
            return t[j]
    return None

GRID = dict(b=[0.7, 0.8, 0.9, 1.0], a=[None, 45, 55, 65],
            v=[0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2],
            L=[0.6, 1.0, 1.5], sig=["top", "cy"], norm=["body", "frame"])

def search(feats, labels, clips):
    best = None
    for b, a, v, L, sig, norm in itertools.product(*GRID.values()):
        p = [int(predict(feats[c], b, a, v, L, sig, norm) is not None) for c in clips]
        m = metrics([labels[c] for c in clips], p)
        key = (round(m["f1"], 4), -m["fpr"])
        if best is None or key > best[0]:
            best = (key, dict(b=b, a=a, v=v, L=L, sig=sig, norm=norm), m)
    return best

if __name__ == "__main__":
    data = load_all()
    feats = {c: frame_feats(d) for c, d in data.items()}
    labels = {c: int(d["label"] == "fall") for c, d in data.items()}
    train, test = project_split(list(data))
    _, P, mtr = search(feats, labels, train)
    pt = [int(predict(feats[c], **P) is not None) for c in test]
    mte = metrics([labels[c] for c in test], pt)
    print("chosen on train:", P); print("train", fmt(mtr)); print("test ", fmt(mte))
    for nm, f in [("le2i", lambda c: not c.startswith(("fall-", "adl-"))), ("ur_cam0", lambda c: c.endswith("cam0")),
                  ("ur_cam1_overhead", lambda c: c.endswith("cam1"))]:
        cl = [c for c in test if f(c)]
        print("  ", nm, fmt(metrics([labels[c] for c in cl], [int(predict(feats[c], **P) is not None) for c in cl])))
    json.dump(P, open("rule_v2_params.json", "w"))
