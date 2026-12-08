"""Items 1 + 2 (R1), replayed through the SHIPPED Analysis/Decision modules.

Item 1 -- follow one person: instead of 'largest box each frame', keep the
detection that overlaps (IoU) the person we followed last frame; fall back to
the largest box only when nothing overlaps for > max_gap_s.

Item 2 -- toward/away-from-camera branch: such a fall keeps BBAR narrow but the
person's box gets much SHORTER fast and the top edge drops. Extra trigger:
  h_now <= shrink * max(h over last L s)  AND  top-edge descent >= v_top
(top descent normalised by the pre-drop body height, per second)."""
import logging, itertools; logging.disable(50)
from evaluate_all import *
from Analysis_Module import AnalysisModule
from Decision_Alert_Module import DecisionAlertModule

def iou(a, b):
    ax0, ay0, ax1, ay1 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx0, by0, bx1, by1 = b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2
    iw = max(0, min(ax1, bx1) - max(ax0, bx0)); ih = max(0, min(ay1, by1) - max(ay0, by0))
    u = a[2]*a[3] + b[2]*b[3] - iw*ih
    return iw*ih/u if u > 0 else 0

def primaries(d, tracker, max_gap_s=1.5, min_iou=0.1):
    """Yields (t, det_dict or None) per sampled frame."""
    last, last_t = None, -1e9
    for f in d["frames"]:
        ds = f["dets"]
        if not ds: yield f["t"], None; continue
        pick = ds[0]
        if tracker and last is not None and f["t"] - last_t <= max_gap_s:
            sc = [iou(last["bbox"], g["bbox"]) for g in ds]; k = int(np.argmax(sc))
            if sc[k] >= min_iou: pick = ds[k]
        last, last_t = pick, f["t"]
        yield f["t"], pick

def run(d, tracker=False, shrink=None, v_top=None, L=1.0):
    a = AnalysisModule(); dec = DecisionAlertModule(cfg, on_event=None, camera_name="eval")
    hist = []   # (t, top_norm, h_norm)
    for t, g in primaries(d, tracker):
        r = a.analyze(Det(g) if g is not None else None, d["W"], d["H"], t=t)
        if dec.process(r, a.track, frame=None) is not None:
            return t
        if g is None or shrink is None: continue
        cx, cy, w, h = [float(v) for v in g["bbox"]]; top, hn = (cy - h/2)/d["H"], h/d["H"]
        hist.append((t, top, hn)); hist = [x for x in hist if x[0] >= t - L]
        hmax = max(x[2] for x in hist)
        if hn <= shrink * hmax:
            best = max(((top - x[1]) / x[2] / (t - x[0]) for x in hist[:-1] if t > x[0] and x[2] > 0.05), default=0)
            if best >= v_top: return t
    return None

GRID = list(itertools.product([0.5, 0.6, 0.7], [0.3, 0.5, 0.8, 1.2]))
def fit(tr):
    best = None
    for s, v in GRID:
        m = metrics([y[c] for c in tr], [int(run(data[c], True, s, v) is not None) for c in tr])
        if best is None or (m["f1"], -m["fpr"]) > best[0]: best = ((m["f1"], -m["fpr"]), (s, v))
    return best[1]

if __name__ == "__main__":
    tr, te = project_split(clips)
    yt = [y[c] for c in te]
    print("split  baseline        ", fmt(metrics(yt, [int(run(data[c]) is not None) for c in te])))
    print("split  +tracker        ", fmt(metrics(yt, [int(run(data[c], True) is not None) for c in te])))
    s, v = fit(tr); print("chosen shrink/v_top on train:", s, v)
    print("split  +tracker+branch ", fmt(metrics(yt, [int(run(data[c], True, s, v) is not None) for c in te])))
    scenes = ["office", "lecture_room_01", "coffee_room_02", "home_02", "urfall"]
    tested = [c for c in clips if scene_id(c) in scenes]; P = {}
    for sc in scenes:
        s2, v2 = fit([c for c in clips if scene_id(c) != sc])
        P.update({c: int(run(data[c], True, s2, v2) is not None) for c in clips if scene_id(c) == sc})
    yy = [y[c] for c in tested]
    print("LOSO   baseline        ", fmt(metrics(yy, [base_pred[c] for c in tested])))
    print("LOSO   +tracker        ", fmt(metrics(yy, [int(run(data[c], True) is not None) for c in tested])))
    print("LOSO   +tracker+branch ", fmt(metrics(yy, [P[c] for c in tested])))
    print("ALL290 baseline        ", fmt(metrics([y[c] for c in clips], [base_pred[c] for c in clips])))
    print("ALL290 +tracker        ", fmt(metrics([y[c] for c in clips], [int(run(data[c], True) is not None) for c in clips])))
