"""Out-of-fold probabilities for skeleton_gbm (5-fold group CV, 3 repeats),
then: per-view breakdown, behaviour without the overhead UR cam1 clips, and
recall at fixed FPR budgets vs the shipped rule."""
import logging; logging.disable(50)
from evaluate_all import *

def oof(clipset, seed, kind="gbm"):
    P = {}
    rng = np.random.RandomState(seed); groups = sorted(set(group_id(c) for c in clipset)); rng.shuffle(groups)
    for i in range(5):
        g = set(groups[i::5]); tr = [c for c in clipset if group_id(c) not in g]; te = [c for c in clipset if group_id(c) in g]
        m = sk.make_model(kind).fit(np.array([V[c] for c in tr]), np.array([y[c] for c in tr]))
        P.update(dict(zip(te, m.predict_proba(np.array([V[c] for c in te]))[:, 1])))
    return P

views = {"le2i": lambda c: not c.startswith(("fall-", "adl-")), "ur_cam0": lambda c: c.endswith("cam0"),
         "ur_cam1_overhead": lambda c: c.endswith("cam1")}
for title, cs in [("ALL 290 clips", clips), ("WITHOUT overhead cam1 (260 clips; matches recommended wall mounting)",
                                              [c for c in clips if not c.endswith("cam1")])]:
    print(f"\n#### {title}")
    Ps = [oof(cs, s) for s in range(3)]
    yy = np.array([y[c] for c in cs]); bp = np.array([base_pred[c] for c in cs])
    print("baseline_shipped", fmt(metrics(yy, bp)))
    for budget in [0.10, 0.15, 0.17, 0.20]:
        rows = []
        for P in Ps:
            p = np.array([P[c] for c in cs]); neg = np.sort(p[yy == 0])[::-1]
            k = int(np.floor(budget * len(neg))); thr = neg[k] + 1e-9 if k < len(neg) else 0
            rows.append(metrics(yy, (p >= thr).astype(int)))
        avg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        print(f"gbm @FPR<={budget:.2f}  ", fmt(avg))
    if title.startswith("ALL"):
        P = Ps[0]; thr = 0.5
        for v, f in views.items():
            cl = [c for c in cs if f(c)]
            print(f"  {v:18s} gbm@0.5 ", fmt(metrics([y[c] for c in cl], [int(P[c] >= thr) for c in cl])),
                  "| baseline", fmt(metrics([y[c] for c in cl], [base_pred[c] for c in cl])))
