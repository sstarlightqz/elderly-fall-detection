"""Compare every R1/R2 method on (a) the project's own held-out split and
(b) repeated 5-fold GROUP cross-validation over all 290 clips (more stable
than one 90-clip test set). Thresholds/params are always fit on the training
part only."""
import logging, sys, yaml, json
logging.disable(logging.CRITICAL)
from common import *
from replay_baseline import run_baseline
import rule_v2, skeleton_model as sk

data = load_all(); clips = sorted(data)
y = {c: int(data[c]["label"] == "fall") for c in clips}
cfg = yaml.safe_load(open(os.path.join(HERE, "..", "system", "config.yaml"), encoding="utf-8"))
cfg["alert"]["snapshot_dir"] = "/tmp/efd_snap"
base_pred = {c: int(run_baseline(data[c], cfg) is not None) for c in clips}
f2 = {c: rule_v2.frame_feats(data[c]) for c in clips}
st = {c: sk.stream(data[c]) for c in clips}
V = {c: sk.clip_vec(st[c]) for c in clips}

def fit_predict(method, tr, te):
    if method == "baseline_shipped":
        return {c: base_pred[c] for c in te}
    if method == "rule_v2_tuned":
        _, P, _ = rule_v2.search(f2, y, tr)
        return {c: int(rule_v2.predict(f2[c], **P) is not None) for c in te}
    if method.startswith("skeleton_"):
        kind = method.split("_")[1]
        m = sk.make_model(kind).fit(np.array([V[c] for c in tr]), np.array([y[c] for c in tr]))
        ptr = m.predict_proba(np.array([V[c] for c in tr]))[:, 1]
        # threshold: maximise F1 on training predictions (inner-fit; conservative 0.5 floor for gbm)
        best = max(np.linspace(0.2, 0.8, 25), key=lambda th: metrics([y[c] for c in tr], (ptr >= th).astype(int))["f1"])
        pte = m.predict_proba(np.array([V[c] for c in te]))[:, 1]
        return {c: int(p >= best) for c, p in zip(te, pte)}

def group_folds(k, seed):
    rng = np.random.RandomState(seed); groups = sorted(set(group_id(c) for c in clips)); rng.shuffle(groups)
    for i in range(k):
        g = set(groups[i::k]); yield [c for c in clips if group_id(c) not in g], [c for c in clips if group_id(c) in g]

METHODS = ["baseline_shipped", "rule_v2_tuned", "skeleton_lr", "skeleton_gbm"]
if __name__ == "__main__":
    tr, te = project_split(clips)
    res = {}
    print("== project held-out split (90 clips) ==")
    for m in METHODS:
        p = fit_predict(m, tr, te); mm = metrics([y[c] for c in te], [p[c] for c in te]); res[m] = {"split": mm}
        print(f"{m:18s}", fmt(mm))
    print("\n== 5-fold group CV x3 repeats (pooled over 290 clips per repeat, mean) ==")
    for m in METHODS:
        reps = []
        for seed in range(3):
            P = {}
            for a, b in group_folds(5, seed): P.update(fit_predict(m, a, b))
            reps.append(metrics([y[c] for c in clips], [P[c] for c in clips]))
        avg = {k: float(np.mean([r[k] for r in reps])) for k in reps[0]}
        res[m]["cv"] = avg
        print(f"{m:18s}", fmt(avg))
    json.dump(res, open("results_r1_r2.json", "w"), indent=1)
