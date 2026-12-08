"""
Decision_Alert_Module.py
โมดูลตัดสินใจและแจ้งเตือน

ประเมินผลลัพธ์จากการวิเคราะห์ (Analysis_Module: BBAR + Temporal Velocity)
ร่วมกับเงื่อนไขตรรกะ (Rule-based Decision Logic) เพื่อจำแนกเหตุการณ์การล้ม
หากพบความผิดปกติจะสั่งการแสดงผลแจ้งเตือนฉุกเฉินและบันทึกภาพถ่าย (Snapshot)

สองโหมดตัดสินใจ (ผลคาลิเบรตจริงอยู่ที่ reports/calibration_comparison.txt):
  - "bbar_primary" (ค่าเริ่มต้น): เกณฑ์ BBAR อย่างเดียว -- Recall สูงสุด
    (0.85 บน held-out test) เหมาะกับงานความปลอดภัยผู้สูงอายุที่การพลาด
    ตรวจจับการล้มจริงมีต้นทุนสูงกว่าการแจ้งเตือนเกินความจำเป็นหนึ่งครั้ง
  - "strict": ต้องมีทั้ง BBAR เกินเกณฑ์ "และ" ความเร็วเชิงเวลาที่นำไปสู่จุดนั้น
    สูงพอ -- ลด False Positive Rate ราวครึ่งหนึ่ง แลกกับ Recall ที่ลดลง
"""
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

import cv2

logger = logging.getLogger("EFD.DecisionAlert")


@dataclass
class FallEvent:
    timestamp: str
    camera_name: str
    confidence: float
    bbar: float
    velocity: float
    snapshot_path: str = ""
    status: str = "ยังไม่ได้รับการช่วยเหลือ"   # per section 4.5 report-output design


class DecisionAlertModule:
    def __init__(self, cfg, on_event=None, camera_name="camera_1"):
        d = cfg["decision"]
        self.mode = d.get("mode", "bbar_primary")
        self.bbar_threshold = d["bbar_threshold"]
        self.velocity_threshold = d["velocity_threshold"]
        self.velocity_lookback_sec = d.get("velocity_lookback_sec", 0.6)
        self.confirm_n = d.get("confirm_consecutive_samples", 2)
        self.bbar_persist_threshold = d.get("bbar_persist_threshold", 0.8)
        self.persist_seconds = d.get("persist_seconds", 0.6)
        self.alert_cooldown_sec = d.get("alert_cooldown_sec", 20)
        # NEW: how long the on-screen "FALL DETECTED" indicator stays visible
        # once raised. Without this, main.py only showed it on the single
        # processed frame where process() returned an event -- at the
        # default 9Hz sample rate that's on screen for about 1/9 of a
        # second, easy to miss entirely. Does NOT affect the alert
        # log/cooldown logic below, only what's drawn on screen.
        self.alert_display_hold_sec = cfg["alert"].get("display_hold_sec", 6.0)

        self.snapshot_dir = cfg["alert"]["snapshot_dir"]
        os.makedirs(self.snapshot_dir, exist_ok=True)

        self.line_cfg = cfg["alert"].get("line", {})
        self.camera_name = camera_name
        self.on_event = on_event   # callback(FallEvent) -- e.g. Database_Module.log_event

        # WHY a time-window vote instead of "N consecutive frames": YOLOv8-Pose
        # frequently loses the detection for a frame or two at the exact
        # moment someone hits the floor (prone / motion-blurred poses are
        # under-represented in what the pretrained model saw) -- a strict
        # consecutive-frame counter gets reset by that gap and can miss the
        # fall entirely, which is the one failure mode this system cannot
        # afford. A short time-window vote tolerates those gaps.
        self._confirm_window_sec = 1.0
        self._recent_fires = deque()   # timestamps where the rule fired
        self._last_alert_t = -1e9
        self._alert_display_until = -1e9   # NEW: on-screen alert hold expiry

    def _rule_fires(self, bbar, velocity, track):
        if bbar < self.bbar_threshold:
            return False
        if self.mode == "strict":
            return velocity >= self.velocity_threshold
        return True   # bbar_primary: geometry alone is the trigger

    def _confidence(self, bbar, velocity, track, t):
        """0-1 confidence score blending all three cues from the paper, for
        the incident log ('Confidence Score' per section 4.6.3) even in
        bbar_primary mode where velocity/persistence don't gate the alert."""
        bbar_component = min(1.0, max(0.0, (bbar - self.bbar_threshold) / max(1e-6, self.bbar_threshold)))
        velocity_component = min(1.0, velocity / max(1e-6, self.velocity_threshold)) if velocity > 0 else 0.0
        persistence = track.bbar_persistence_ratio(t - self.persist_seconds, self.bbar_persist_threshold)
        score = 0.5 * min(1.0, 0.5 + 0.5 * bbar_component) + 0.3 * velocity_component + 0.2 * persistence
        return round(min(1.0, score), 3)

    def process(self, analysis_result, track, frame=None):
        """Call once per analyzed frame. Returns a FallEvent if a NEW alert
        was raised this call, else None."""
        if analysis_result is None:
            return None   # missed detection: NOT held against an in-progress vote (see __init__ note)

        t = analysis_result["t"]
        bbar = analysis_result["bbar"]
        velocity = self.velocity_lookback_velocity(track)

        # NEW: if the on-screen alert is still showing but the person is
        # clearly back upright, clear it early instead of waiting out
        # alert_display_hold_sec -- a caregiver shouldn't have to wonder
        # whether an old alert on screen is stale.
        if self._alert_display_until > -1e9 and bbar < self.bbar_threshold * 0.6:
            self._alert_display_until = -1e9

        if self._rule_fires(bbar, velocity, track):
            self._recent_fires.append(t)
        while self._recent_fires and (t - self._recent_fires[0]) > self._confirm_window_sec:
            self._recent_fires.popleft()

        if len(self._recent_fires) < self.confirm_n:
            return None

        if (t - self._last_alert_t) < self.alert_cooldown_sec:
            return None   # inside cooldown window, suppress duplicate alert

        self._last_alert_t = t
        self._alert_display_until = t + self.alert_display_hold_sec
        self._recent_fires.clear()
        confidence = self._confidence(bbar, velocity, track, t)
        snapshot_path = self._save_snapshot(frame, t)

        event = FallEvent(
            timestamp=datetime.fromtimestamp(t).isoformat(timespec="seconds"),
            camera_name=self.camera_name, confidence=confidence,
            bbar=round(bbar, 3), velocity=round(velocity, 3), snapshot_path=snapshot_path,
        )
        logger.warning(f"[ALERT] Fall detected on {self.camera_name} "
                        f"(confidence={confidence}, BBAR={bbar:.2f}, velocity={velocity:.2f})")
        self._notify_line(event)
        if self.on_event:
            self.on_event(event)
        return event

    def alert_active(self, t):
        """True while the on-screen 'FALL DETECTED' indicator should still
        be shown. NOT the same as process()'s return value, which is a
        FallEvent only on the single frame a NEW alert was raised (and only
        once per alert_cooldown_sec) -- this stays True for
        alert_display_hold_sec afterwards (or until the person is seen back
        upright, see process()) so a human watching the feed actually has a
        chance to notice it."""
        return t < self._alert_display_until

    def velocity_lookback_velocity(self, track):
        return track.vertical_velocity(lookback_sec=self.velocity_lookback_sec)

    def _save_snapshot(self, frame, t):
        if frame is None:
            return ""
        fname = f"fall_{self.camera_name}_{int(t)}.jpg"
        path = os.path.join(self.snapshot_dir, fname)
        try:
            cv2.imwrite(path, frame)
        except Exception as e:  # pragma: no cover - defensive
            logger.error(f"failed to save snapshot: {e}")
            return ""
        return path

    def _notify_line(self, event: FallEvent):
        if not self.line_cfg.get("enabled"):
            return
        token = self.line_cfg.get("channel_access_token")
        to_id = self.line_cfg.get("to_user_id")
        if not token or not to_id:
            logger.warning("LINE alert enabled but channel_access_token/to_user_id missing; skipping send.")
            return
        try:
            import requests
            requests.post(
                "https://api.line.me/v2/bot/message/push",
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                json={"to": to_id, "messages": [{
                    "type": "text",
                    "text": (f"[EFD ALERT] ตรวจพบการล้ม กล้อง {event.camera_name} "
                             f"เวลา {event.timestamp} (ความมั่นใจ {event.confidence:.0%})"),
                }]},
                timeout=5,
            )
        except Exception as e:  # network issues shouldn't crash the detection loop
            logger.error(f"LINE notify failed: {e}")
