"""How should skeleton_gbm's alert threshold be set so it holds up in a NEW
room? Inner-CV on the training scenes picks the threshold that keeps
out-of-fold FPR <= budget; evaluated leave-one-scene-out."""
import logging; logging.disable(50)
from evaluate_all import *
scenes = ["office", "lecture_room_01", "coffee_room_02", "home_02", "urfall"]
def inner_thr(tr, budget, kind):
    P = {}; rng = np.random.RandomState(0); gs = sorted(set(scene_id(c) + "|" + group_id(c) for c in tr))
    sc = sorted(set(scene_id(c) for c in tr))   # inner folds = leave-one-SCENE-out too
    for s in sc:
        a = [c for c in tr if scene_id(c) != s]; b = [c for c in tr if scene_id(c) == s]
        m = sk.make_model(kind).fit(np.array([V[c] for c in a]), np.array([y[c] for c in a]))
        P.update(dict(zip(b, m.predict_proba(np.array([V[c] for c in b]))[:, 1])))
    neg = np.sort([P[c] for c in tr if y[c] == 0])[::-1]; k = int(np.floor(budget * len(neg)))
    return neg[min(k, len(neg) - 1)] + 1e-9
tested = [c for c in clips if scene_id(c) in scenes]
yy = [y[c] for c in tested]
print("baseline_shipped   ", fmt(metrics(yy, [base_pred[c] for c in tested])))
for kind in ["gbm", "lr"]:
    for budget in [0.05, 0.10, 0.15]:
        P = {}
        for s in scenes:
            tr = [c for c in clips if scene_id(c) != s]; te = [c for c in clips if scene_id(c) == s]
            th = inner_thr(tr, budget, kind)
            m = sk.make_model(kind).fit(np.array([V[c] for c in tr]), np.array([y[c] for c in tr]))
            P.update({c: int(p >= th) for c, p in zip(te, m.predict_proba(np.array([V[c] for c in te]))[:, 1])})
        print(f"{kind} inner-FPR<={budget:.2f}", fmt(metrics(yy, [P[c] for c in tested])))
