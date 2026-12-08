"""
Pose_Estimation_Module.py
โมดูลสกัดพิกัดโครงกระดูก

ใช้ไลบรารี Ultralytics YOLOv8-Pose (น้ำหนักสำเร็จรูป / pretrained, COCO
17-keypoint standard) สำหรับประมวลผลภาพและสกัดจุดสำคัญ (Keypoints) บนร่างกาย
มนุษย์ในแต่ละเฟรมภาพ ตามบทที่ 5.2 ของรายงาน

หมายเหตุสำคัญ: โมดูลนี้ "ไม่ได้เทรนโมเดลใหม่" -- ใช้น้ำหนักสำเร็จรูปตามที่
บทที่ 3.5.1 ระบุไว้ (ลดเวลาและทรัพยากรในการฝึกโมเดลจากศูนย์) ผลการทดลองของเรา
เอง (reports/why_no_pose_training.md) ก็ยืนยันว่าการเทรนโมเดล pose ใหม่จาก
ชุดข้อมูล COCO-format ที่เตรียมไว้ (EFD/EDF2) ไม่คุ้มค่าเวลาเทรนที่เพิ่มขึ้น
มหาศาลบนฮาร์ดแวร์ CPU-only เมื่อเทียบกับน้ำหนักสำเร็จรูป
"""
import logging
import os

import numpy as np
from ultralytics import YOLO

logger = logging.getLogger("EFD.PoseEstimation")

# COCO 17-keypoint order (matches รูปที่ 2.1 in the report)
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


class ModelWeightsMissingError(RuntimeError):
    """Model Weights File Missing Error (per section 5.4.2 / 6.4 error catalogue)."""


class Detection:
    """One detected person in one frame."""

    __slots__ = ("bbox_xywh", "conf", "keypoints_xy", "keypoints_conf")

    def __init__(self, bbox_xywh, conf, keypoints_xy, keypoints_conf):
        self.bbox_xywh = bbox_xywh          # (cx, cy, w, h) in pixels
        self.conf = conf                    # detection confidence
        self.keypoints_xy = keypoints_xy    # (17, 2) pixel coords, may be None
        self.keypoints_conf = keypoints_conf  # (17,) per-keypoint confidence, may be None

    @property
    def bbar(self):
        """Bounding Box Aspect Ratio = width / height."""
        _, _, w, h = self.bbox_xywh
        return float(w / h) if h > 0 else 0.0

    @property
    def num_visible_keypoints(self, thresh=0.5):
        if self.keypoints_conf is None:
            return 0
        return int((self.keypoints_conf > thresh).sum())


class PoseEstimationModule:
    def __init__(self, weights_path="./models/yolov8n-pose.pt", conf_threshold=0.5,
                 imgsz=320, device="cpu"):
        if not os.path.exists(weights_path):
            raise ModelWeightsMissingError(
                f"[CRITICAL] YOLOv8-Pose Weights File not found in path: '{weights_path}'. "
                f"Please verify file installation."
            )
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.device = device
        logger.info(f"Loading YOLOv8-Pose weights from {weights_path} (device={device})")
        self.model = YOLO(weights_path)

    def infer(self, frame):
        """Runs pose estimation on one BGR frame (numpy array, as read by
        OpenCV). Returns a list of Detection objects, sorted by bbox area
        descending (the biggest person in frame is index 0 -- the usual
        proxy for 'the person nearest camera / most likely subject')."""
        results = self.model.predict(
            frame, imgsz=self.imgsz, conf=self.conf_threshold, device=self.device, verbose=False,
        )[0]

        detections = []
        if results.boxes is not None and len(results.boxes) > 0:
            boxes_xywh = results.boxes.xywh.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()

            kp_xy_all, kp_conf_all = None, None
            if results.keypoints is not None:
                kp_xy_all = results.keypoints.xy.cpu().numpy()
                if results.keypoints.conf is not None:
                    kp_conf_all = results.keypoints.conf.cpu().numpy()

            for i in range(len(boxes_xywh)):
                kp_xy = kp_xy_all[i] if kp_xy_all is not None else None
                kp_conf = kp_conf_all[i] if kp_conf_all is not None else None
                # cast to native python floats -- numpy.float32 slips past
                # sqlite3's type adapter and silently gets stored as a BLOB
                bbox_xywh = tuple(float(v) for v in boxes_xywh[i])
                detections.append(Detection(bbox_xywh, float(confs[i]), kp_xy, kp_conf))

            detections.sort(key=lambda d: d.bbox_xywh[2] * d.bbox_xywh[3], reverse=True)

        return detections

    @staticmethod
    def draw_overlay(frame, detections, skeleton_pairs=None):
        """Draws bbox + skeleton overlay on a copy of `frame` for the display
        window (section 4.5, 'Skeleton Overlay')."""
        import cv2
        out = frame.copy()
        pairs = skeleton_pairs or [
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
            (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2),
        ]
        for det in detections:
            cx, cy, w, h = det.bbox_xywh
            x1, y1, x2, y2 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if det.keypoints_xy is not None:
                for a, b in pairs:
                    if det.keypoints_conf is not None and (det.keypoints_conf[a] < 0.3 or det.keypoints_conf[b] < 0.3):
                        continue
                    pa, pb = det.keypoints_xy[a], det.keypoints_xy[b]
                    cv2.line(out, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (255, 200, 0), 2)
                for j, (px, py) in enumerate(det.keypoints_xy):
                    if det.keypoints_conf is not None and det.keypoints_conf[j] < 0.3:
                        continue
                    cv2.circle(out, (int(px), int(py)), 3, (0, 0, 255), -1)
        return out
