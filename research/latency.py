"""Item 3: time from fall to alert.
The dataset ships without frame-level fall annotations, so fall ONSET is a
proxy taken from the pose track: the start of the largest downward drop of
the person's bbox centre (normalised by body height) within any 1.5 s window.
Alert time = first alert of each method. Reported for true positives only."""
import logging; logging.disable(50)
from evaluate_all import *

def onset(d):
    P = sk.per_frame(d)
    if len(P) < 2: return None
    t, cy, hh = P[:, 0], P[:, 4], P[:, 5]; best, bi = 0, None
    for j in range(1, len(P)):
        for i in range(np.searchsorted(t, t[j] - 1.5), j):
            if hh[i] > 0.05:
                v = (cy[j] - cy[i]) / hh[i]
                if v > best: best, bi = v, i
    return t[bi] if bi is not None else None

def summarize(name, lat):
    a = np.array(lat)
    print(f"{name:22s} n={len(a):3d}  median {np.median(a):.2f}s  p90 {np.percentile(a,90):.2f}s  max {a.max():.2f}s  "
          f"<=5s: {np.mean(a<=5)*100:.0f}%  <=2s: {np.mean(a<=2)*100:.0f}%")

if __name__ == "__main__":
    falls = [c for c in clips if y[c] == 1]
    on = {c: onset(data[c]) for c in falls}
    lat_b = []
    for c in falls:
        ta = run_baseline(data[c], cfg)
        if ta is not None and on[c] is not None: lat_b.append(max(0.0, ta - on[c]))
    # skeleton gbm, out-of-fold (5-fold group CV seed 0), threshold 0.5
    lat_g = []
    rng = np.random.RandomState(0); gs = sorted(set(group_id(c) for c in clips)); rng.shuffle(gs)
    for i in range(5):
        G = set(gs[i::5]); tr = [c for c in clips if group_id(c) not in G]
        m = sk.make_model("gbm").fit(np.array([V[c] for c in tr]), np.array([y[c] for c in tr]))
        for c in falls:
            if group_id(c) in G:
                ta = sk.first_alert(m, st[c], 0.5)
                if ta is not None and on[c] is not None: lat_g.append(max(0.0, ta - on[c]))
    summarize("baseline (rule)", lat_b); summarize("skeleton_gbm @0.5", lat_g)
    import json; json.dump({"baseline": lat_b, "skeleton_gbm": lat_g}, open("latency.json", "w"))
