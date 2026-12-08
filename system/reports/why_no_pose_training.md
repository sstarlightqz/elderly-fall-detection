# Why YOLOv8-Pose is used pretrained, not fine-tuned or trained from scratch

This was the original open question in the task brief: dataset.py's original
maintainer had already downloaded `yolov8n-cls.pt` / `yolo11n-cls.pt`, and
the project ships two Roboflow COCO-format exports (`EDF2.v1i.coco.zip`:
14,568 bounding-box-only "Human" images; `EFD.v1i.coco.zip`: 10,005 images
with full 17-keypoint COCO-format pose annotations, each tagged
`fall`/`non-fall` via `extra.user_tags`) that COULD be used to fine-tune or
retrain a pose/detection model. The brief asked explicitly to find the best
fix if any training step turned out to cost too much time.

**The decision: don't train the pose model at all.** Three independent
reasons converged on this:

1. **The report itself already argues against it** (section 3.5.1): it
   picks YOLOv8-Pose specifically *because* pretrained weights are free and
   skip the cost of training a detector from zero. That's the report's own
   stated design rationale, not something this implementation is deviating
   from.

2. **Hardware reality.** Every environment available for this work is
   CPU-only, 2 cores (both the sandbox this was built in, and the
   `device_bash` VM mounting the user's own folder). YOLOv8-Pose fine-tuning
   normally runs 50-100+ epochs; even the much lighter *classification*
   fine-tune in the CNN-clip-classifier track (a few hundred short 8-frame
   clips, linear-probe / frozen backbone -- the cheapest possible training
   mode) still took ~15-19s/epoch. A pose model, with its extra keypoint
   regression heads, over the full 10k-image EFD.v1i.coco set, unfrozen
   enough to move the needle on keypoint accuracy, would be realistically
   many hours to days on this hardware. That's the "unrealistic training
   time" the brief warned about -- caught before it was run, not after.

3. **It isn't the bottleneck.** BBAR and Temporal Velocity are BULK
   geometric signals (whole bounding-box width/height and its center's
   motion) -- they don't need pixel-perfect keypoint localization, just a
   reasonably accurate person bounding box. The pretrained COCO weights
   already handle "person, in an unusual pose" reasonably well because COCO
   itself contains a huge variety of human poses. The empirical proof is in
   evaluation_report.md: the shipped system hits **F1=0.826** (Accuracy
   0.789, Precision 0.938, Recall 0.738) on a genuinely held-out, leakage-safe
   test split, using the pose model exactly as downloaded, zero training.
   There was nothing left on the table to justify the training cost.

Where fine-tuning WOULD have been worth the cost: if the deployment camera
had a very unusual viewing angle (e.g. straight-down ceiling-mounted, which
COCO barely represents) or very poor lighting the pretrained weights
genuinely couldn't cope with. Section 6.3 of the report flags exactly this
("camera angle and lighting affect keypoint accuracy") as a real limitation
-- worth revisiting if this is deployed somewhere with an unusual camera
setup, but not something to pay for speculatively.
