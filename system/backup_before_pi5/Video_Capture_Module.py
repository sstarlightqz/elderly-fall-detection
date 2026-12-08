"""
Video_Capture_Module.py
โมดูลจัดการสัญญาณภาพ

หน้าที่: เชื่อมต่อกับกล้องเว็บแคมหรือกล้องวงจรปิด (หรือไฟล์วิดีโอ สำหรับทดสอบ)
เพื่อดึงข้อมูลภาพวิดีโอแบบสตรีมมิ่งเข้าสู่ระบบ และปรับขนาดเฟรมภาพให้เหมาะสม
กับการประมวลผล (ตามบทที่ 5.2 ของรายงาน)
"""
import logging
import time

import cv2

logger = logging.getLogger("EFD.VideoCapture")


class CameraStreamError(RuntimeError):
    """Camera Stream Connection Error (per section 5.4.2 / 6.4 error catalogue)."""


class VideoCaptureModule:
    def __init__(self, source=0, frame_width=640, frame_height=480, retry_attempts=3, retry_delay_sec=2.0):
        self.source = source
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.retry_attempts = retry_attempts
        self.retry_delay_sec = retry_delay_sec
        self.cap = None

    def open(self):
        last_err = None
        for attempt in range(1, self.retry_attempts + 1):
            self.cap = cv2.VideoCapture(self.source)
            if self.cap is not None and self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
                logger.info(f"Video source opened: {self.source}")
                return self
            last_err = f"attempt {attempt}/{self.retry_attempts} failed to open source={self.source}"
            logger.warning(last_err)
            time.sleep(self.retry_delay_sec)
        raise CameraStreamError(
            f"[CRITICAL] Camera Stream Connection Error: could not open video source "
            f"'{self.source}' after {self.retry_attempts} attempts. "
            f"Please verify the camera is connected / the RTSP URL is reachable."
        )

    @property
    def fps(self):
        if self.cap is None:
            return 0.0
        return self.cap.get(cv2.CAP_PROP_FPS) or 0.0

    def read(self):
        """Returns (ok, frame) at the source's NATIVE resolution/aspect
        ratio. We deliberately do NOT force-resize here: this dataset alone
        mixes 640x240, 320x240 and 320x180 clips, and stretching all of them
        to one fixed WxH distorts body proportions right before BBAR (a
        width/height ratio!) gets computed from it -- confirmed by direct
        A/B measurement, see reports/why_no_forced_resize.md. frame_width/
        frame_height in config are only a *request* to a live camera's
        driver (harmless no-op for a video file); YOLO's own preprocessing
        already letterboxes to imgsz while preserving aspect ratio, so
        there's nothing to gain by resizing twice."""
        if self.cap is None:
            raise CameraStreamError("[CRITICAL] Camera Stream Connection Error: read() called before open().")
        return self.cap.read()

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            logger.info("Video source released.")

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
