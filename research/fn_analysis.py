"""R1 step 1: why does the shipped rule miss real falls? Categorise every
false negative (test split first, then train) by cause."""
import logging, yaml
logging.disable(logging.CRITICAL)
from common import *
from replay_baseline import run_baseline
from Analysis_Module import AnalysisModule

def profile(d):
    fr = d["frames"]; n = len(fr)
    det_rate = sum(1 for f in fr if f["dets"]) / max(1, n)
    a = AnalysisModule(); bb = []; best_v_at_cross = 0; max_v = 0
    for f in fr:
        r = a.analyze(Det(f["dets"][0]) if f["dets"] else None, d["W"], d["H"], t=f["t"])
        if r is None: continue
        bb.append(r["bbar"]); v = a.track.vertical_velocity(0.6); max_v = max(max_v, v)
        if r["bbar"] >= 0.8: best_v_at_cross = max(best_v_at_cross, v)
    # keypoint view: torso angle from vertical (shoulder mid -> hip mid)
    ang = []
    for f in fr:
        if not f["dets"] or f["dets"][0]["kxy"] is None: continue
        k, c = f["dets"][0]["kxy"], f["dets"][0]["kc"]
        if min(c[5], c[6], c[11], c[12]) < 0.3: continue
        sh = (k[5] + k[6]) / 2; hp = (k[11] + k[12]) / 2; dx, dy = hp - sh
        ang.append(np.degrees(np.arctan2(abs(dx), abs(dy) + 1e-6)))
    return dict(n=n, det_rate=det_rate, max_bbar=max(bb) if bb else 0, max_v=max_v,
                v_at_cross=best_v_at_cross, max_torso=max(ang) if ang else -1, n_torso=len(ang))

def cause(p):
    if p["det_rate"] < 0.5: return "detector_lost_person"
    if p["max_bbar"] < 0.8:
        return "bbar_never_wide(torso_tilt_ok)" if p["max_torso"] >= 60 else "bbar_never_wide(fall_toward_camera/occluded)"
    return "bbar_wide_but_velocity_low"

if __name__ == "__main__":
    cfg = yaml.safe_load(open(os.path.join(HERE, "..", "system", "config.yaml"), encoding="utf-8"))
    cfg["alert"]["snapshot_dir"] = "/tmp/efd_snap"
    data = load_all(); train, test = project_split(list(data))
    for name, cl in [("TEST", test), ("TRAIN", train)]:
        fns = [c for c in cl if data[c]["label"] == "fall" and run_baseline(data[c], cfg) is None]
        print(f"\n== {name}: {len(fns)} false negatives ==")
        from collections import Counter; cnt = Counter()
        for c in fns:
            p = profile(data[c]); k = cause(p); cnt[k] += 1
            print(f"{c:24s} {k:45s} det={p['det_rate']:.2f} maxBBAR={p['max_bbar']:.2f} "
                  f"v@cross={p['v_at_cross']:.2f} maxV={p['max_v']:.2f} torso={p['max_torso']:.0f}")
        print(dict(cnt))
