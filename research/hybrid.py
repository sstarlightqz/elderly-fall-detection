"""R2: Hybrid A+B. Stage A (skeleton_gbm, real-time) finds the moment the fall
probability peaks; stage B (Track B's frozen YOLOv8n-cls linear probe) looks
only at the frames around that moment and the two probabilities are averaged.
Also re-runs Track B alone on clean folds -- the shipped Track B checkpoint was
trained on groups that overlap Track A's test split, so its 0.917 cannot be
compared or fused as-is."""
import logging; logging.disable(50)
from evaluate_all import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

E = {}
for c in clips:
    z = np.load(os.path.join(HERE, "cache", "cls", c + ".npz")); E[c] = (z["t"], z["e"].astype(np.float32))

def emb_clip8(c):
    t, e = E[c]; idx = np.round(np.linspace(0, len(e) - 1, 8)).astype(int); return e[idx].mean(0)

def emb_window(c, tc, before=1.0, after=2.0):
    t, e = E[c]; m = (t >= tc - before) & (t <= tc + after)
    return e[m].mean(0) if m.any() else e.mean(0)

def peak_time(model, c):
    t, X = st[c]
    if len(X) == 0: return E[c][0][len(E[c][0]) // 2]
    p = model.predict_proba(X)[:, 1]; return t[int(np.argmax(p >= p.max() - 1e-9))]

def lr(): return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))

def best_thr(yt, p): return max(np.linspace(0.2, 0.8, 25), key=lambda th: metrics(yt, (p >= th).astype(int))["f1"])

def run(method, tr, te):
    ytr = np.array([y[c] for c in tr])
    if method == "trackB_clip8":
        m = lr().fit(np.array([emb_clip8(c) for c in tr]), ytr)
        th = best_thr(ytr, m.predict_proba(np.array([emb_clip8(c) for c in tr]))[:, 1])
        return {c: int(p >= th) for c, p in zip(te, m.predict_proba(np.array([emb_clip8(c) for c in te]))[:, 1])}
    g = sk.make_model("gbm").fit(np.array([V[c] for c in tr]), ytr)
    def probs(cs, mb):
        pa = g.predict_proba(np.array([V[c] for c in cs]))[:, 1]
        pb = mb.predict_proba(np.array([emb_window(c, peak_time(g, c)) for c in cs]))[:, 1]
        return (pa + pb) / 2
    mb = lr().fit(np.array([emb_window(c, peak_time(g, c)) for c in tr]), ytr)
    th = best_thr(ytr, probs(tr, mb))
    return {c: int(p >= th) for c, p in zip(te, probs(te, mb))}

if __name__ == "__main__":
    tr, te = project_split(clips)
    for m in ["trackB_clip8", "hybrid_gbm+B"]:
        p = run(m, tr, te); print("split", f"{m:14s}", fmt(metrics([y[c] for c in te], [p[c] for c in te])))
    noncam1 = [c for c in clips if not c.endswith("cam1")]
    for m in ["trackB_clip8", "hybrid_gbm+B"]:
        for title, cs in [("cv_all", clips), ("cv_no_cam1", noncam1)]:
            reps = []
            for seed in range(3):
                P = {}; rng = np.random.RandomState(seed); gs = sorted(set(group_id(c) for c in cs)); rng.shuffle(gs)
                for i in range(5):
                    G = set(gs[i::5]); P.update(run(m, [c for c in cs if group_id(c) not in G], [c for c in cs if group_id(c) in G]))
                reps.append(metrics([y[c] for c in cs], [P[c] for c in cs]))
            print(title, f"{m:14s}", fmt({k: float(np.mean([r[k] for r in reps])) for k in reps[0]}))
