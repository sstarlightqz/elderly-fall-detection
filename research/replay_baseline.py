"""Replays the SHIPPED Analysis_Module + Decision_Alert_Module over cached
pose output. Must reproduce reports/evaluation_report.md (F1 0.826) before any
new idea is trusted."""
import yaml
from common import *
from Analysis_Module import AnalysisModule
from Decision_Alert_Module import DecisionAlertModule

def run_baseline(d, cfg):
    a = AnalysisModule(); dec = DecisionAlertModule(cfg, on_event=None, camera_name="eval")
    first = None
    for fr in d["frames"]:
        prim = Det(fr["dets"][0]) if fr["dets"] else None
        r = a.analyze(prim, d["W"], d["H"], t=fr["t"])
        if dec.process(r, a.track, frame=None) is not None and first is None:
            first = fr["t"]
    return first

if __name__ == "__main__":
    cfg = yaml.safe_load(open(os.path.join(HERE, "..", "system", "config.yaml"), encoding="utf-8"))
    cfg["alert"]["snapshot_dir"] = "/tmp/efd_snap"
    data = load_all()
    train, test = project_split(list(data))
    for name, cl in [("train", train), ("test", test)]:
        y = [int(data[c]["label"] == "fall") for c in cl]
        p = [int(run_baseline(data[c], cfg) is not None) for c in cl]
        print(name, len(cl), fmt(metrics(y, p)))
