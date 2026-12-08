"""Shared helpers: load cached pose, the project's exact group split, metrics."""
import glob, os, pickle, random, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "system"))
CACHE = os.path.join(HERE, "cache", os.environ.get("EFD_CACHE", "pose_rgb"))

class Det:
    """Duck-types Pose_Estimation_Module.Detection from cached values."""
    __slots__ = ("bbox_xywh", "conf", "keypoints_xy", "keypoints_conf")
    def __init__(self, d):
        self.bbox_xywh = tuple(float(v) for v in d["bbox"]); self.conf = d["conf"]
        self.keypoints_xy = d["kxy"]; self.keypoints_conf = d["kc"]
    @property
    def bbar(self):
        _, _, w, h = self.bbox_xywh
        return float(w / h) if h > 0 else 0.0

def load_all():
    out = {}
    for f in sorted(glob.glob(os.path.join(CACHE, "*.pkl"))):
        d = pickle.load(open(f, "rb")); out[d["clip"]] = d
    return out

def group_id(c):
    return c.rsplit("-cam", 1)[0] if "-cam" in c else c

def scene_id(c):
    """Recording location: coffee_room_01, home_02, office, lecture_room_01, urfall."""
    if c.startswith(("fall-", "adl-")): return "urfall"
    return c.rsplit("-", 1)[0]

def project_split(clips, test_frac=0.3, seed=42):
    """Identical to system/evaluate.py: shuffle sorted groups with seed 42, first 30% = test."""
    random.seed(seed)
    groups = sorted(set(group_id(c) for c in clips)); random.shuffle(groups)
    test = set(groups[: max(1, int(len(groups) * test_frac))])
    return [c for c in clips if group_id(c) not in test], [c for c in clips if group_id(c) in test]

def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p)
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, acc=(tp + tn) / max(1, len(y)), prec=prec, rec=rec,
                f1=2 * prec * rec / max(1e-9, prec + rec), fpr=fp / max(1, fp + tn))

def fmt(m):
    return (f"Acc {m['acc']:.3f} | Prec {m['prec']:.3f} | Rec {m['rec']:.3f} | F1 {m['f1']:.3f} | "
            f"FPR {m['fpr']:.3f} | TP/FP/FN/TN {m['tp']}/{m['fp']}/{m['fn']}/{m['tn']}")
