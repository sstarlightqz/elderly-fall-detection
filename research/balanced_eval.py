"""Fairer score: evaluate only on scenes that contain BOTH falls and
non-falls (Le2i office, lecture_room_01, coffee_room_02, home_02 = 112 clips),
where the room itself cannot give the answer away. Models are still trained by
5-fold group CV over all 290 clips (3 repeats); first-frame-only is the
'scene shortcut' reference."""
import logging; logging.disable(50)
from hybrid import *
BAL = {"office", "lecture_room_01", "coffee_room_02", "home_02"}
def first_pred(tr, te):
    m = lr().fit(np.array([E[c][1][0] for c in tr]), np.array([y[c] for c in tr]))
    return {c: int(p >= 0.5) for c, p in zip(te, m.predict_proba(np.array([E[c][1][0] for c in te]))[:, 1])}
fns = {"baseline_shipped(rgb fix)": lambda tr, te: {c: base_pred[c] for c in te},
       "skeleton_gbm": lambda tr, te: fit_predict("skeleton_gbm", tr, te),
       "trackB_clip8": lambda tr, te: run("trackB_clip8", tr, te),
       "hybrid_gbm+B": lambda tr, te: run("hybrid_gbm+B", tr, te),
       "first_frame_only(shortcut)": first_pred}
sub = [c for c in clips if scene_id(c) in BAL]
for name, f in fns.items():
    reps = []
    for seed in range(3):
        P = {}
        for a, b in group_folds(5, seed): P.update(f(a, b))
        reps.append(metrics([y[c] for c in sub], [P[c] for c in sub]))
    print(f"{name:28s}", fmt({k: float(np.mean([r[k] for r in reps])) for k in reps[0]}))
