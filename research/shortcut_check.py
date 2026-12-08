"""Sanity check: can Track B tell fall from non-fall using ONLY the first
frame of the clip (before anything happens)? If yes, it is recognising the
room / camera, not the fall."""
import logging; logging.disable(50)
from hybrid import *
def first(c): return E[c][1][0]
def bg_pred(tr, te):
    m = lr().fit(np.array([first(c) for c in tr]), np.array([y[c] for c in tr]))
    return {c: int(p >= 0.5) for c, p in zip(te, m.predict_proba(np.array([first(c) for c in te]))[:, 1])}
for title, cs in [("all", clips), ("le2i_only", [c for c in clips if not c.startswith(("fall-", "adl-"))]),
                  ("ur_cam0_only", [c for c in clips if c.endswith("cam0")])]:
    P = {}; rng = np.random.RandomState(0); gs = sorted(set(group_id(c) for c in cs)); rng.shuffle(gs)
    for i in range(5):
        G = set(gs[i::5]); P.update(bg_pred([c for c in cs if group_id(c) not in G], [c for c in cs if group_id(c) in G]))
    print(f"FIRST-FRAME-ONLY {title:12s}", fmt(metrics([y[c] for c in cs], [P[c] for c in cs])))
# leave-one-scene-out for Le2i scenes that contain both classes, train on everything else
from collections import Counter
print(Counter((scene_id(c), y[c]) for c in clips))
for meth in ["trackB_clip8", "hybrid_gbm+B"]:
    pass
