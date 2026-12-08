# Ablation: conf_threshold=0.5 (this run) vs 0.35 (shipped)

Section 4.6.1 of the report suggests `conf=0.5` as an example minimum
detection confidence. We measured it directly instead of assuming it:
this is the SAME evaluate.py, same 290 clips, same decision thresholds --
only `model.conf_threshold` differs from what's in the shipped config.yaml.

A person who has just hit the floor is a pose YOLOv8-Pose's pretrained
weights saw far less of than someone standing or walking, so its detection
confidence on a genuine fall is often lower than on an upright person.
Result: at conf=0.5 the detector silently drops the person during a chunk
of real fall clips (Recall=0.639 here vs 0.787+ at conf=0.35 -- see
evaluation_report.md), which is the one failure mode this project cannot
afford. Lowering it to 0.35 recovers most of that recall at an acceptable
cost in extra low-confidence detections, which the BBAR/velocity rule
downstream filters out anyway. This run predates the aspect-ratio fix
documented in why_no_forced_resize.md, so its absolute numbers aren't
directly comparable to the final report either -- it's kept here purely as
evidence for the conf_threshold decision, isolated from that other change.

# EFD -- Evaluation Report (chapter 5.4.3) -- conf_threshold=0.5 run

Total clips: 290 (Le2i + UR Fall Detection, held-out test split: 90 clips)
Decision mode: bbar_primary  |  bbar_threshold=0.8  velocity_threshold=0.15

| Metric | Value |
|---|---|
| Accuracy | 0.700 |
| Precision | 0.886 |
| Recall | 0.639 |
| F1-score | 0.743 |
| False Positive Rate | 0.172 |
| Avg. pose-inference FPS (CPU) | 28.0 |
| TP / FP / FN / TN | 39 / 5 / 22 / 24 |
