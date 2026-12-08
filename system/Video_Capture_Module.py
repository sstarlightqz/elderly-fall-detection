"""
Video_Capture_Module.py
โมดูลจัดการสัญญาณภาพ

หน้าที่: เชื่อมต่อกับกล้องเว็บแคมหรือกล้องวงจรปิด (หรือไฟล์วิดีโอ สำหรับทดสอบ)
เพื่อดึงข้อมูลภาพวิดีโอแบบสตรีมมิ่งเข้าสู่ระบบ และปรับขนาดเฟรมภาพให้เหมาะสม
กับการประมวลผล (ตามบทที่ 5.2 ของรายงาน)

รองรับ Raspberry Pi 5:
  - Pi Camera Module (สายแพ CSI) ผ่าน Picamera2/libcamera
    (บน Pi 5 OpenCV เปิดกล้อง CSI ตรง ๆ ไม่ได้)
  - กล้อง USB (UVC) ผ่าน OpenCV + V4L2
  - ไฟล์วิดีโอ / RTSP URL ผ่าน OpenCV เหมือนเดิม
และยังใช้บน Windows/PC ได้เหมือนเดิม (ถ้าไม่มี picamera2 จะข้ามไปใช้ OpenCV เอง)

ค่า video.source ที่ใช้ได้ (ใน config.yaml หรือ --source):
  "auto"                 ลอง CSI ก่อน ถ้าไม่มีจะหา USB ตัวแรกที่อ่านภาพได้
  "csi" / "csi:1"        Pi Camera Module ตัวที่ 0 / 1 (Pi 5 มีช่อง CSI 2 ช่อง)
  "usb" / "usb:1"        กล้อง USB ตัวแรก / ตัวที่ 2 ที่หาเจอ
  0, 1, ...              เลข index ของ OpenCV (เหมือนเดิม) ถ้าเปิดไม่ได้และมีกล้อง CSI
                         จะ fallback ไปใช้ CSI ให้อัตโนมัติ
  "/dev/video8"          ระบุอุปกรณ์ V4L2 ตรง ๆ
  path/to.mp4, rtsp://   ไฟล์วิดีโอ / กล้องวงจรปิด
"""
import glob
import logging
import os
import sys
import threading
import time

import cv2

logger = logging.getLogger("EFD.VideoCapture")

IS_LINUX = sys.platform.startswith("linux")


class CameraStreamError(RuntimeError):
    """Camera Stream Connection Error (per section 5.4.2 / 6.4 error catalogue)."""


# -----------------------------------------------------------------------------
# Backends: each exposes open() -> bool, read() -> (ok, frame BGR), fps, release()
# -----------------------------------------------------------------------------
class _OpenCVBackend:
    """cv2.VideoCapture: USB webcam (V4L2 on Linux), video file or RTSP URL."""

    def __init__(self, source, frame_width, frame_height, live):
        self.source = source
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.live = live
        self.cap = None
        self.name = f"opencv:{source}"

    def open(self):
        if self.live and IS_LINUX:
            # Force V4L2 on Linux/Pi: the default GStreamer path in some
            # OpenCV builds can't open UVC cameras on Pi OS Bookworm.
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_V4L2)
        else:
            self.cap = cv2.VideoCapture(self.source)
        if self.cap is None or not self.cap.isOpened():
            self.release()
            return False
        if self.live:
            if IS_LINUX:
                # MJPG lets most USB2 webcams deliver 640x480 at full frame rate.
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep driver-side lag small
            # On Pi 5 the CSI pipeline exposes /dev/video0..N (rp1-cfe) which
            # "open" fine but never deliver a frame -- verify with a real read.
            ok, frame = self.cap.read()
            if not ok or frame is None:
                self.release()
                return False
        return True

    def read(self):
        return self.cap.read()

    @property
    def fps(self):
        return (self.cap.get(cv2.CAP_PROP_FPS) or 0.0) if self.cap is not None else 0.0

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class _Picamera2Backend:
    """Raspberry Pi Camera Module (CSI) via Picamera2/libcamera."""

    def __init__(self, camera_num, frame_width, frame_height, fps=30.0):
        self.camera_num = camera_num
        self.frame_width = frame_width
        self.frame_height = frame_height
        self._fps = float(fps)
        self.picam = None
        self.name = f"picamera2:csi{camera_num}"

    def open(self):
        from picamera2 import Picamera2  # imported lazily: only exists on a Pi

        self.picam = Picamera2(self.camera_num)
        config = self.picam.create_video_configuration(
            # libcamera "RGB888" is stored as B,G,R per pixel == OpenCV's BGR,
            # so frames go straight into YOLO / cv2.imshow without conversion.
            main={"size": (int(self.frame_width), int(self.frame_height)), "format": "RGB888"},
            controls={"FrameRate": self._fps},
            buffer_count=4,
        )
        self.picam.configure(config)
        self.picam.start()
        frame = self.picam.capture_array("main")  # verify the camera really streams
        return frame is not None

    def read(self):
        try:
            frame = self.picam.capture_array("main")
        except Exception as e:  # camera unplugged / libcamera error
            logger.error(f"Picamera2 read failed: {e}")
            return False, None
        if frame is None:
            return False, None
        if frame.ndim == 3 and frame.shape[2] == 4:  # just in case of an XBGR format
            frame = frame[:, :, :3]
        return True, frame

    @property
    def fps(self):
        return self._fps if self.picam is not None else 0.0

    def release(self):
        if self.picam is not None:
            try:
                self.picam.stop()
            finally:
                self.picam.close()
                self.picam = None


# -----------------------------------------------------------------------------
# Camera discovery helpers
# -----------------------------------------------------------------------------
def list_csi_cameras():
    """Indices (for Picamera2(n)) of CSI cameras. Empty if picamera2 isn't installed."""
    try:
        from picamera2 import Picamera2
    except Exception:
        return []
    try:
        info = Picamera2.global_camera_info()
    except Exception as e:
        logger.debug(f"Picamera2.global_camera_info() failed: {e}")
        return []
    # libcamera also lists UVC webcams; those have "usb" in their Id.
    return [i for i, cam in enumerate(info) if "usb" not in str(cam.get("Id", "")).lower()]


def list_usb_cameras():
    """V4L2 device paths of USB webcams on Linux (skips Pi 5 rp1-cfe/ISP/codec nodes).
    On other OSes returns OpenCV indices 0..3 to probe."""
    if not IS_LINUX:
        return [0, 1, 2, 3]
    devices = []
    for sys_path in sorted(glob.glob("/sys/class/video4linux/video*"),
                           key=lambda p: int(p.rsplit("video", 1)[1] or 0)):
        try:
            if "/usb" in os.path.realpath(os.path.join(sys_path, "device")):
                devices.append("/dev/" + os.path.basename(sys_path))
        except OSError:
            continue
    return devices


def _parse_source(source):
    """Normalise config/CLI values. Returns (kind, value):
    kind in {"auto", "csi", "usb", "index", "path"}."""
    if source is None:
        return "auto", None
    if isinstance(source, int):
        return "index", source
    s = str(source).strip()
    if s.isdigit():  # "--source 0" arrives from argparse as a string
        return "index", int(s)
    low = s.lower()
    if low == "auto":
        return "auto", None
    for prefix in ("csi", "picamera", "picamera2"):
        if low == prefix or low.startswith(prefix + ":"):
            num = low.split(":", 1)[1] if ":" in low else "0"
            return "csi", int(num or 0)
    if low == "usb" or low.startswith("usb:"):
        num = low.split(":", 1)[1] if ":" in low else "0"
        return "usb", int(num or 0)
    return "path", s


# -----------------------------------------------------------------------------
# Public module (same API as before: open/read/fps/release + context manager)
# -----------------------------------------------------------------------------
class VideoCaptureModule:
    def __init__(self, source=0, frame_width=640, frame_height=480, retry_attempts=3,
                 retry_delay_sec=2.0, camera_fps=30.0, drop_stale_frames=True):
        """
        drop_stale_frames: for LIVE cameras only. A background thread keeps
            only the newest frame, so if pose inference is slower than the
            camera the system never falls behind real time (alerts would
            otherwise get later and later as frames pile up in the buffer).
            Ignored for video files, which must be read frame by frame.
        """
        self.source = source
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.retry_attempts = retry_attempts
        self.retry_delay_sec = retry_delay_sec
        self.camera_fps = camera_fps
        self.drop_stale_frames = drop_stale_frames
        self.backend = None
        self.is_live = False

        self._thread = None
        self._lock = threading.Condition()
        self._latest = None
        self._latest_id = 0
        self._returned_id = 0
        self._stream_ok = True
        self._stop = False

    # backward compatibility: some callers looked at .cap directly
    @property
    def cap(self):
        return getattr(self.backend, "cap", None)

    def _candidates(self):
        """Backends to try, in order, for the configured source."""
        kind, value = _parse_source(self.source)
        w, h = self.frame_width, self.frame_height
        cands = []
        if kind in ("auto", "csi"):
            csi = list_csi_cameras()
            if kind == "csi" and value not in csi:
                logger.warning(f"CSI camera {value} not found by Picamera2 (found: {csi}).")
            nums = [value] if kind == "csi" else csi[:1]
            cands += [_Picamera2Backend(n, w, h, self.camera_fps) for n in nums]
        if kind in ("auto", "usb"):
            usb = list_usb_cameras()
            if kind == "usb":
                usb = usb[value:value + 1] if IS_LINUX else [value]
            cands += [_OpenCVBackend(d, w, h, live=True) for d in usb]
        if kind == "csi" and not cands:
            # Explicit CSI but picamera2 missing -> still try USB so the system runs.
            cands += [_OpenCVBackend(d, w, h, live=True) for d in list_usb_cameras()]
        if kind == "index":
            cands.append(_OpenCVBackend(value, w, h, live=True))
            # Pi 5: index 0 is often an rp1-cfe node, not a camera. Fall back
            # to a CSI camera, then to whichever USB camera actually works.
            cands += [_Picamera2Backend(n, w, h, self.camera_fps) for n in list_csi_cameras()[:1]]
            if IS_LINUX:
                cands += [_OpenCVBackend(d, w, h, live=True) for d in list_usb_cameras()
                          if d != f"/dev/video{value}"]
        if kind == "path":
            live = value.startswith("/dev/video") or "://" in value
            cands.append(_OpenCVBackend(value, w, h, live=live))
        return cands

    def open(self):
        for attempt in range(1, self.retry_attempts + 1):
            for backend in self._candidates():
                try:
                    ok = backend.open()
                except Exception as e:
                    logger.warning(f"{backend.name}: open failed ({e})")
                    ok = False
                if ok:
                    self.backend = backend
                    self.is_live = getattr(backend, "live", True)
                    logger.info(f"Video source opened: {self.source} -> {backend.name} "
                                f"({self.fps:.1f} fps)")
                    if self.is_live and self.drop_stale_frames:
                        self._start_reader()
                    return self
                try:
                    backend.release()
                except Exception:
                    pass
            logger.warning(f"attempt {attempt}/{self.retry_attempts} failed to open source={self.source}")
            if attempt < self.retry_attempts:
                time.sleep(self.retry_delay_sec)
        raise CameraStreamError(
            f"[CRITICAL] Camera Stream Connection Error: could not open video source "
            f"'{self.source}' after {self.retry_attempts} attempts. "
            f"Please verify the camera is connected / the RTSP URL is reachable. "
            f"(Pi: CSI cameras found={list_csi_cameras()}, USB cameras found={list_usb_cameras()}; "
            f"check `rpicam-hello --list-cameras` and `v4l2-ctl --list-devices`.)"
        )

    @property
    def fps(self):
        return self.backend.fps if self.backend is not None else 0.0

    # --- latest-frame reader thread (live cameras) ---------------------------
    def _start_reader(self):
        self._stop = False
        self._stream_ok = True
        self._thread = threading.Thread(target=self._reader_loop, name="EFD-camera", daemon=True)
        self._thread.start()

    def _reader_loop(self):
        fails = 0
        while not self._stop:
            ok, frame = self.backend.read()
            if not ok or frame is None:
                fails += 1
                if fails >= 30:  # ~1 s of consecutive failures => camera is gone
                    logger.error("live camera stopped delivering frames.")
                    with self._lock:
                        self._stream_ok = False
                        self._lock.notify_all()
                    return
                time.sleep(0.03)
                continue
            fails = 0
            with self._lock:
                self._latest = frame
                self._latest_id += 1
                self._lock.notify_all()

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
        there's nothing to gain by resizing twice.

        Live camera + drop_stale_frames: blocks until a frame newer than the
        last one returned is available, and always returns the newest one."""
        if self.backend is None:
            raise CameraStreamError("[CRITICAL] Camera Stream Connection Error: read() called before open().")
        if self._thread is None:
            return self.backend.read()
        with self._lock:
            got = self._lock.wait_for(
                lambda: self._latest_id > self._returned_id or not self._stream_ok, timeout=5.0)
            if not got or self._latest_id <= self._returned_id:
                return False, None
            self._returned_id = self._latest_id
            return True, self._latest

    def release(self):
        if self._thread is not None:
            self._stop = True
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.backend is not None:
            self.backend.release()
            self.backend = None
            logger.info("Video source released.")

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
