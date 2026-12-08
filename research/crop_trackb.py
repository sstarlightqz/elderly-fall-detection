"""Item 5 evaluation: person-crop Track B alone and fused with skeleton_gbm,
on CV, balanced scenes, unseen rooms (LOSO), plus the first-frame shortcut test."""
import logging; logging.disable(50)
from hybrid import *
C = {}
for c in clips:
    z = np.load(os.path.join(HERE, "cache", "crop", c + ".npz")); C[c] = (z["t"], z["e"].astype(np.float32))
ZERO = np.zeros(C[clips[0]][1].shape[1] if len(C[clips[0]][1]) else 1024, np.float32)
def c8(c):
    t, e = C[c]
    if len(e) == 0: return ZERO
    return e[np.round(np.linspace(0, len(e) - 1, 8)).astype(int)].mean(0)
def cwin(c, tc, before=1.0, after=2.0):
    t, e = C[c]
    if len(e) == 0: return ZERO
    m = (t >= tc - before) & (t <= tc + after); return e[m].mean(0) if m.any() else e.mean(0)
def cfirst(c):
    t, e = C[c]; return e[0] if len(e) else ZERO
def runc(method, tr, te):
    ytr = np.array([y[c] for c in tr])
    if method in ("crop_clip8", "crop_first_frame"):
        f = c8 if method == "crop_clip8" else cfirst
        m = lr().fit(np.array([f(c) for c in tr]), ytr)
        th = 0.5 if method == "crop_first_frame" else best_thr(ytr, m.predict_proba(np.array([f(c) for c in tr]))[:, 1])
        return {c: int(p >= th) for c, p in zip(te, m.predict_proba(np.array([f(c) for c in te]))[:, 1])}
    g = sk.make_model("gbm").fit(np.array([V[c] for c in tr]), ytr)
    mb = lr().fit(np.array([cwin(c, peak_time(g, c)) for c in tr]), ytr)
    def probs(cs):
        return (g.predict_proba(np.array([V[c] for c in cs]))[:, 1] + mb.predict_proba(np.array([cwin(c, peak_time(g, c)) for c in cs]))[:, 1]) / 2
    th = best_thr(ytr, probs(tr))
    return {c: int(p >= th) for c, p in zip(te, probs(te))}
METH = ["crop_first_frame", "crop_clip8", "hybrid_gbm+crop"]
if __name__ == "__main__":
    tr, te = project_split(clips)
    for m in METH:
        p = runc(m, tr, te); print(f"split {m:18s}", fmt(metrics([y[c] for c in te], [p[c] for c in te])))
    for m in METH:
        P = {}
        for a, b in group_folds(5, 0): P.update(runc(m, a, b))
        print(f"CV5   {m:18s}", fmt(metrics([y[c] for c in clips], [P[c] for c in clips])))
    scenes = ["office", "lecture_room_01", "coffee_room_02", "home_02", "urfall"]
    tested = [c for c in clips if scene_id(c) in scenes]
    for m in METH:
        P = {}
        for s in scenes: P.update(runc(m, [c for c in clips if scene_id(c) != s], [c for c in clips if scene_id(c) == s]))
        print(f"LOSO  {m:18s}", fmt(metrics([y[c] for c in tested], [P[c] for c in tested])),
              " ".join(f"{s}:{metrics([y[c] for c in tested if scene_id(c)==s],[P[c] for c in tested if scene_id(c)==s])['f1']:.2f}" for s in scenes))
