# Why Video_Capture_Module does not resize frames to a fixed WxH

An earlier version of this pipeline resized every incoming frame to a fixed
`frame_width x frame_height` (640x480, taken from config.yaml) before
running pose estimation on it. This looked harmless -- it's a common
pattern -- but it was silently corrupting the exact numbers the decision
rule depends on.

**The dataset mixes aspect ratios.** A direct check of the 290 Le2i +
UR Fall clips found three distinct native resolutions:

| Resolution | Aspect ratio |
|---|---|
| 640 x 240 | 2.67 : 1 |
| 320 x 240 | 4 : 3 |
| 320 x 180 | 16 : 9 |

Forcing all of them to 640x480 (4:3) stretches the 640x240 clips
horizontally-squished and the 320x180 clips vertically-stretched. BBAR is
*defined* as bbox width/height -- stretching the frame directly distorts
the one number the whole decision rule is built on, and also visibly hurts
the pose detector's confidence on the now-anatomically-wrong proportions.

**Measured impact:** re-running the full 290-clip evaluation with the
resize removed (same thresholds, same everything else) took Recall from
0.639 to 0.787 on a conf=0.5 run, and after also fixing the confidence
threshold (see ablation_conf_threshold_0.5.md), the final calibrated system
reached Recall=0.738 / F1=0.826 -- versus an artificially depressed reading
under the old code that would have led to *worse* thresholds being chosen
during calibration, not just a worse-looking number.

**The fix:** `Video_Capture_Module.read()` now returns frames at their
native resolution/aspect ratio, full stop. `frame_width`/`frame_height` in
config.yaml are kept only as a *request* to a live camera's driver (a
webcam or CCTV stream normally has one fixed native aspect ratio anyway, so
this is a non-issue there) -- they're a no-op for a video file. YOLOv8-Pose's
own preprocessing already letterboxes to `imgsz` while preserving aspect
ratio (padding, not stretching), so there was nothing to gain by resizing
twice, only accuracy to lose by doing it wrong once.

**Takeaway for anyone extending this project:** if you add a new video
source with yet another aspect ratio, do NOT reintroduce a stretch-resize.
If you need to downscale for speed, resize keeping aspect ratio (letterbox
or center-crop), never `cv2.resize(frame, (fixed_w, fixed_h))` on a
BBAR-based pipeline.
