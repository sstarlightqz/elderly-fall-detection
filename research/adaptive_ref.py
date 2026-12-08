"""Item 4 (R1) -- per-person / per-camera self-calibration, testable on clips:
instead of a fixed BBAR >= 0.8, compare BBAR with the SAME person's own
upright reference (median BBAR of their first 1.5 s of detections in this
view), and normalise velocity by their upright box height. A real deployment
would learn the reference over hours; clips only give ~1.5 s, so this is a
lower bound on what calibration can do."""
import logging, itertools; logging.disable(50)
from evaluate_all import *

def series(d):
    P = sk.per_frame(d); return P  # t, bbar, torso, top, cy, h, head

def predict(P, k, v, L=0.6, ref_s=1.5):
    if len(P) < 3: return None
    t, bb, _, _, cy, hh, _ = P.T
    m = t <= t[0] + ref_s
    ref_b = np.median(bb[m]); ref_h = np.median(hh[m])
    if ref_h <= 0.05: ref_h = hh.max()
    for j in range(1, len(P)):
        if bb[j] < max(0.55, k * ref_b): continue
        i0 = np.searchsorted(t, t[j] - L)
        best = max(((cy[j] - cy[i]) / ref_h / (t[j] - t[i]) for i in range(i0, j) if t[j] > t[i]), default=0)
        if best >= v: return t[j]
    return None

GRID = list(itertools.product([1.6, 1.8, 2.0, 2.3, 2.6, 3.0], [0.3, 0.4, 0.5, 0.6, 0.8, 1.0]))
S = {c: series(data[c]) for c in clips}
def fit(tr):
    return max(GRID, key=lambda g: (metrics([y[c] for c in tr], [int(predict(S[c], *g) is not None) for c in tr])["f1"],))
if __name__ == "__main__":
    tr, te = project_split(clips); g = fit(tr); print("chosen k, v:", g)
    print("split  adaptive", fmt(metrics([y[c] for c in te], [int(predict(S[c], *g) is not None) for c in te])))
    P = {}
    for a, b in group_folds(5, 0):
        g2 = fit(a); P.update({c: int(predict(S[c], *g2) is not None) for c in b})
    print("CV5    adaptive", fmt(metrics([y[c] for c in clips], [P[c] for c in clips])))
    scenes = ["office", "lecture_room_01", "coffee_room_02", "home_02", "urfall"]; P = {}
    for s in scenes:
        g2 = fit([c for c in clips if scene_id(c) != s]); P.update({c: int(predict(S[c], *g2) is not None) for c in clips if scene_id(c) == s})
    tested = [c for c in clips if scene_id(c) in scenes]
    print("LOSO   adaptive", fmt(metrics([y[c] for c in tested], [P[c] for c in tested])))
