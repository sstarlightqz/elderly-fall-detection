"""
Analysis_Module.py
โมดูลวิเคราะห์เชิงเรขาคณิตและความเร็ว

คำนวณค่าอัตราส่วนกรอบขอบเขต (Bounding Box Aspect Ratio: BBAR) ตามแนวทางของ
Rehouma & Boukadoum (2025) และคำนวณอัตราความเร็วเชิงเวลา (Temporal Velocity
Metrics) ตามแนวทางของ Rougier et al. (2011).

BBAR = width / height ของกรอบขอบเขตที่ล้อมรอบตัวบุคคล
  - ยืน/นั่งปกติ: ความสูง >> ความกว้าง -> BBAR ต่ำ (~0.3-0.6)
  - ล้มลงนอนราบ: ความกว้าง >> ความสูง -> BBAR สูงขึ้นอย่างก้าวกระโดด (~0.9-1.6+)

Temporal (Vertical) Velocity = อัตราการเปลี่ยนแปลงตำแหน่งจุดศูนย์กลางกรอบ
ขอบเขตในแนวดิ่ง ต่อหน่วยเวลา หน่วยเป็น "สัดส่วนความสูงเฟรมภาพต่อวินาที"
(frame-heights / second) เพื่อให้ค่าไม่ขึ้นกับความละเอียดภาพ/ระยะห่างจากกล้อง
ค่าเป็นบวก = เคลื่อนที่ลง (จากพื้นบนไปพื้นล่างของภาพ)
"""
import logging
import math
import time
from collections import deque

logger = logging.getLogger("EFD.Analysis")


class PersonTrackState:
    """Rolling history for ONE tracked person, used to derive Temporal
    Velocity across frames. A simple nearest-centroid continuity check
    resets history when the "biggest box in frame" jumps too far to
    plausibly be the same person (e.g. a different person/camera cut)."""

    def __init__(self, history_seconds=2.0):
        self.history_seconds = history_seconds
        self.samples = deque()   # (t, cx_norm, cy_norm, bbar)

    def reset(self):
        self.samples.clear()

    def update(self, t, cx_norm, cy_norm, bbar, max_jump_norm=0.35):
        if self.samples:
            _, last_cx, last_cy, _ = self.samples[-1]
            jump = math.hypot(cx_norm - last_cx, cy_norm - last_cy)
            if jump > max_jump_norm:
                logger.debug(f"track continuity broken (jump={jump:.3f}); resetting history")
                self.reset()

        self.samples.append((t, cx_norm, cy_norm, bbar))
        cutoff = t - self.history_seconds
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()

    @property
    def current_bbar(self):
        return self.samples[-1][3] if self.samples else 0.0

    def vertical_velocity(self, lookback_sec=None):
        """Max downward vertical velocity (frame-heights/sec) observed within
        `lookback_sec` of the most recent sample (None = whole history)."""
        if len(self.samples) < 2:
            return 0.0
        t_now = self.samples[-1][0]
        best = 0.0
        pts = list(self.samples)
        for i in range(1, len(pts)):
            t0, _, cy0, _ = pts[i - 1]
            t1, _, cy1, _ = pts[i]
            if lookback_sec is not None and (t_now - t1) > lookback_sec:
                continue
            dt = t1 - t0
            if dt <= 0:
                continue
            v = (cy1 - cy0) / dt
            best = max(best, v)
        return best

    def bbar_persistence_ratio(self, since_t, bbar_thresh):
        window = [b for (t, _, _, b) in self.samples if t >= since_t]
        if not window:
            return 0.0
        return sum(b >= bbar_thresh for b in window) / len(window)


class AnalysisModule:
    """Wraps a single PersonTrackState and exposes the two headline metrics
    (BBAR, Temporal Velocity) plus the frame-normalization helper."""

    def __init__(self, history_seconds=2.0):
        self.track = PersonTrackState(history_seconds=history_seconds)

    def analyze(self, detection, frame_width, frame_height, t=None):
        """detection: a Pose_Estimation_Module.Detection (or None if nobody
        was detected this frame). Returns dict with bbar / velocity / raw
        centroid, or None if there's nothing to analyze this frame."""
        if detection is None:
            return None
        t = time.time() if t is None else t
        cx, cy, w, h = detection.bbox_xywh
        cx_norm, cy_norm = cx / frame_width, cy / frame_height
        bbar = detection.bbar

        self.track.update(t, cx_norm, cy_norm, bbar)
        velocity = self.track.vertical_velocity()

        return {
            "t": t, "bbar": bbar, "velocity": velocity,
            "cx_norm": cx_norm, "cy_norm": cy_norm,
        }
