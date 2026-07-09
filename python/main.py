#!/usr/bin/env python3
"""
main.py
ADAS Object Detection Pipeline (YOLOv3 + risk scoring), Python reference
implementation. Prototyping/tuning counterpart to the deployable C++ pipeline
in src/main.cpp — same config file, same scoring logic.

Usage:
    python3 main.py --source data/sample_video/drive_clip.mp4
    python3 main.py --source 0                     # webcam
    python3 main.py --source data/sample_images/scene1.jpg --no-display

Options:
    --config PATH       path to adas_config.yaml (default: config/adas_config.yaml)
    --conf FLOAT         override detection.confidence_threshold
    --nms FLOAT           override detection.nms_threshold
    --no-display          run headless (useful for batch/offline scoring)
    --save-video PATH     write annotated output to a video file
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from detector import Detector, DetectorConfig
from risk_assessment import RiskAssessor, RiskConfig
from utils import CsvLogger, draw_risk_assessed_object, load_config

ADAS_CLASSES = {
    "car", "truck", "bus", "motorbike", "bicycle", "train",
    "person", "traffic light", "stop sign",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ADAS YOLOv3 object detection pipeline")
    p.add_argument("--source", default="0", help="video/image path, or '0' for webcam")
    p.add_argument("--config", default="config/adas_config.yaml")
    p.add_argument("--conf", type=float, default=None, help="override confidence threshold")
    p.add_argument("--nms", type=float, default=None, help="override NMS threshold")
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--save-video", default=None)
    return p.parse_args()


def build_detector_config(cfg: dict, args: argparse.Namespace) -> DetectorConfig:
    model = cfg["model"]
    detection = cfg["detection"]
    return DetectorConfig(
        cfg_path=model["cfg_path"],
        weights_path=model["weights_path"],
        names_path=model["names_path"],
        input_width=model.get("input_width", 416),
        input_height=model.get("input_height", 416),
        scale=model.get("scale", 1 / 255.0),
        swap_rb=model.get("swap_rb", True),
        use_cuda=model.get("use_cuda", False),
        confidence_threshold=args.conf if args.conf is not None else detection["confidence_threshold"],
        nms_threshold=args.nms if args.nms is not None else detection["nms_threshold"],
        min_box_area_px=detection.get("min_box_area_px", 400),
    )


def build_risk_config(cfg: dict) -> RiskConfig:
    zones = cfg["zones"]
    risk = cfg["risk_assessment"]
    return RiskConfig(
        ego_lane_fraction=zones.get("ego_lane_fraction", 0.34),
        near_box_height_fraction=risk.get("near_box_height_fraction", 0.45),
        mid_box_height_fraction=risk.get("mid_box_height_fraction", 0.22),
        critical_score_threshold=risk.get("critical_score_threshold", 0.70),
        class_weight=risk.get("class_weight", {}),
        zone_weight=risk.get("zone_weight", {}),
        distance_weight=risk.get("distance_weight", {}),
    )


def is_image_file(path: str) -> bool:
    return Path(path).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    print("[ADAS] Loading YOLOv3 model...")
    detector = Detector(build_detector_config(cfg, args))
    detector.set_class_filter(ADAS_CLASSES)
    risk_assessor = RiskAssessor(build_risk_config(cfg))

    csv_logger = CsvLogger(cfg.get("logging", {}).get("csv_log", "results/detections_log.csv"))

    def process_frame(frame, frame_id: int):
        t0 = time.perf_counter()
        detections = detector.detect(frame)
        scored = risk_assessor.assess(detections, (frame.shape[1], frame.shape[0]))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        for obj in scored:
            draw_risk_assessed_object(frame, obj)

        critical = RiskAssessor.select_critical(scored)
        if critical:
            cv2.putText(frame, f"CRITICAL OBJECTS: {len(critical)}", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.putText(frame, f"inference: {elapsed_ms:.1f} ms", (15, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        csv_logger.log_frame(frame_id, scored)
        return frame, elapsed_ms

    try:
        if is_image_file(args.source):
            frame = cv2.imread(args.source)
            if frame is None:
                print(f"[ADAS] ERROR: could not read image: {args.source}", file=sys.stderr)
                return 1
            frame, ms = process_frame(frame, 1)
            print(f"[ADAS] Inference: {ms:.1f} ms")
            out_path = Path(cfg.get("logging", {}).get("output_dir", "results/")) / "annotated_output.jpg"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), frame)
            print(f"[ADAS] Saved annotated frame to {out_path}")
            if not args.no_display:
                cv2.imshow("ADAS - YOLOv3 Object Detection", frame)
                cv2.waitKey(0)
        else:
            source = 0 if args.source == "0" else args.source
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                print(f"[ADAS] ERROR: could not open source: {args.source}", file=sys.stderr)
                return 1

            writer = None
            if args.save_video:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                writer = cv2.VideoWriter(args.save_video, fourcc, fps, (w, h))

            frame_id = 0
            total_ms = 0.0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_id += 1
                frame, ms = process_frame(frame, frame_id)
                total_ms += ms

                if writer is not None:
                    writer.write(frame)

                if not args.no_display:
                    cv2.imshow("ADAS - YOLOv3 Object Detection", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27 or key == ord("q"):
                        break

            cap.release()
            if writer is not None:
                writer.release()
            if frame_id > 0:
                print(f"[ADAS] Processed {frame_id} frames, avg inference "
                      f"{total_ms / frame_id:.1f} ms/frame ({1000.0 * frame_id / total_ms:.1f} FPS)")
    finally:
        csv_logger.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
