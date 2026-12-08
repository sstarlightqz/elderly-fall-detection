"""
main.py -- ระบบตรวจจับการล้มของผู้สูงอายุ (Elderly Fall Detection)
จุดเริ่มต้นโปรแกรม: ประกอบโมดูลทั้งหมดเข้าด้วยกันตามสถาปัตยกรรมบทที่ 4:

  Video_Capture_Module -> Pose_Estimation_Module -> Analysis_Module
        -> Decision_Alert_Module -> Database_Module

ใช้งาน:
  python main.py                       # เปิดกล้องเว็บแคมตาม config.yaml
  python main.py --source path/to.mp4  # ทดสอบกับไฟล์วิดีโอ
  python main.py --source csi          # Raspberry Pi Camera Module (Picamera2)
  python main.py --source usb          # กล้อง USB ตัวแรก (V4L2)
  python main.py --no-display          # รันแบบไม่เปิดหน้าต่างวิดีโอ (headless)
"""
import argparse
import logging
import os
import sys
import time

import cv2
import yaml

from Analysis_Module import AnalysisModule
from Database_Module import DatabaseConnectionError, DatabaseModule
from Decision_Alert_Module import DecisionAlertModule
from Pose_Estimation_Module import ModelWeightsMissingError, PoseEstimationModule
from Video_Capture_Module import CameraStreamError, VideoCaptureModule

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("EFD.Main")


def load_config(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run(cfg, source_override=None, display=True, camera_name="camera_1", max_frames=None):
    video_cfg = cfg["video"]
    source = source_override if source_override is not None else video_cfg["source"]

    db = DatabaseModule(cfg["database"]["path"])
    decision = DecisionAlertModule(cfg, on_event=db.log_event, camera_name=camera_name)
    analysis = AnalysisModule()
    pose = PoseEstimationModule(
        weights_path=cfg["model"]["weights_path"], conf_threshold=cfg["model"]["conf_threshold"],
        imgsz=cfg["model"]["imgsz"], device=cfg["model"]["device"],
    )

    target_hz = video_cfg.get("target_sample_hz", 9.0)

    with VideoCaptureModule(source, video_cfg["frame_width"], video_cfg["frame_height"],
                            camera_fps=video_cfg.get("camera_fps", 30.0),
                            drop_stale_frames=video_cfg.get("drop_stale_frames", True)) as cam:
        src_fps = cam.fps or 25.0
        sample_every = max(1, round(src_fps / target_hz))
        # Live camera + drop_stale_frames: frames older than "now" are skipped,
        # so counting frames no longer tracks time. Schedule inference by the
        # clock instead (~target_hz on average), video files keep frame counting.
        time_sampling = cam.is_live and cam.drop_stale_frames
        sample_period = 1.0 / target_hz
        next_due = 0.0
        if time_sampling:
            logger.info(f"live camera fps={src_fps:.1f}, pose inference scheduled at ~{target_hz:.1f} Hz "
                        f"(stale frames dropped)")
        else:
            logger.info(f"source fps={src_fps:.1f}, sampling every {sample_every} frame(s) "
                        f"(~{src_fps / sample_every:.1f} Hz pose inference)")

        frame_idx = 0
        t_loop_start = time.time()
        n_inferred = 0

        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                logger.info("end of stream / camera read failed, stopping.")
                break

            if time_sampling:
                t_now = time.time()
                do_infer = t_now >= next_due
                if do_infer:
                    # keep a steady ~target_hz on average; if we fell more than
                    # one period behind (slow inference), restart the schedule
                    if t_now - next_due > sample_period:
                        next_due = t_now + sample_period
                    else:
                        next_due += sample_period
            else:
                do_infer = frame_idx % sample_every == 0

            if do_infer:
                t_now = time.time()
                detections = pose.infer(frame)
                primary = detections[0] if detections else None
                frame_h, frame_w = frame.shape[:2]
                result = analysis.analyze(primary, frame_w, frame_h, t=t_now)
                event = decision.process(result, analysis.track, frame=frame)
                n_inferred += 1

                if display:
                    overlay = PoseEstimationModule.draw_overlay(frame, detections) if detections else frame.copy()
                    fps_est = n_inferred / max(1e-6, time.time() - t_loop_start)
                    cv2.putText(overlay, f"FPS(infer): {fps_est:.1f}", (10, 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    if result:
                        cv2.putText(overlay, f"BBAR: {result['bbar']:.2f}", (10, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    # NEW: hold the alert on screen for alert.display_hold_sec
                    # (config.yaml) instead of just the single frame `event`
                    # is non-None on -- see Decision_Alert_Module.alert_active().
                    if decision.alert_active(t_now):
                        h_ov, w_ov = overlay.shape[:2]
                        cv2.rectangle(overlay, (0, 0), (w_ov - 1, h_ov - 1), (0, 0, 255), 8)
                        cv2.putText(overlay, "!!! FALL DETECTED !!!", (10, 80),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
                    cv2.imshow("EFD - Elderly Fall Detection", overlay)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("user requested quit ('q')")
                        break

            frame_idx += 1
            if max_frames and frame_idx >= max_frames:
                break

    if display:
        cv2.destroyAllWindows()
    db.export_csv(cfg["database"]["export_csv_path"])
    db.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--source", default=None, help="override video.source (e.g. a file path for testing)")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--camera-name", default="camera_1")
    args = ap.parse_args()

    try:
        cfg = load_config(args.config)
        run(cfg, source_override=args.source, display=not args.no_display, camera_name=args.camera_name)
    except ModelWeightsMissingError as e:
        logger.critical(str(e))
        sys.exit(2)
    except CameraStreamError as e:
        logger.critical(str(e))
        sys.exit(3)
    except DatabaseConnectionError as e:
        logger.critical(str(e))
        sys.exit(4)
    except KeyboardInterrupt:
        logger.info("interrupted by user, shutting down.")


if __name__ == "__main__":
    main()
