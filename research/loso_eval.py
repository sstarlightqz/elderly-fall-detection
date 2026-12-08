"""Hardest test = a room the model has never seen. Leave-one-scene-out over
the 5 scenes that contain both classes (4 Le2i rooms + UR-Fall), training on
all other clips (incl. fall-only scenes)."""
import logging; logging.disable(50)
from balanced_eval import *
scenes = ["office", "lecture_room_01", "coffee_room_02", "home_02", "urfall"]
allP = {n: {} for n in fns}
for s in scenes:
    tr = [c for c in clips if scene_id(c) != s]; te = [c for c in clips if scene_id(c) == s]
    for n, f in fns.items(): allP[n].update(f(tr, te))
tested = [c for c in clips if scene_id(c) in scenes]
for n in fns:
    print(f"{n:28s}", fmt(metrics([y[c] for c in tested], [allP[n][c] for c in tested])))
    print("   " + " ".join(f"{s}:F1={metrics([y[c] for c in tested if scene_id(c)==s],[allP[n][c] for c in tested if scene_id(c)==s])['f1']:.2f}" for s in scenes))
