#!/usr/bin/env python3
"""
evaluate.py
Runs the full detection + risk-assessment pipeline against
test/test_scenarios/*.json and prints a per-scenario report: detected
objects, assigned zone/proximity/risk, and whether the scenario's expected
alert level was reproduced. Intended as the "does this still behave
correctly" regression check to run after any threshold or model change.

Ground-truth scenario schema (test/test_scenarios/*.json) — extends the
tune_thresholds.py schema with an optional "expected_alert" field:
{
  "image": "data/sample_images/scene1.jpg",
  "objects": [{"class": "person", "box": [x, y, w, h]}],
  "expected_alert": "CRITICAL"   // LOW | MODERATE | CRITICAL | NONE
}

Usage:
    python3 scripts/evaluate.py --scenarios test/test_scenarios
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import cv2  # noqa: E402

from detector import Detector, DetectorConfig  # noqa: E402
from risk_assessment import RiskAssessor, RiskConfig, RiskLevel  # noqa: E402
from utils import load_config  # noqa: E402

ADAS_CLASSES = {
    "car", "truck", "bus", "motorbike", "bicycle", "train",
    "person", "traffic light", "stop sign",
}


def build_detector(cfg: dict) -> Detector:
    model, detection = cfg["model"], cfg["detection"]
    detector = Detector(DetectorConfig(
        cfg_path=model["cfg_path"], weights_path=model["weights_path"],
        names_path=model["names_path"],
        input_width=model.get("input_width", 416), input_height=model.get("input_height", 416),
        confidence_threshold=detection["confidence_threshold"],
        nms_threshold=detection["nms_threshold"],
        min_box_area_px=detection.get("min_box_area_px", 400),
    ))
    detector.set_class_filter(ADAS_CLASSES)
    return detector


def build_risk_assessor(cfg: dict) -> RiskAssessor:
    zones, risk = cfg["zones"], cfg["risk_assessment"]
    return RiskAssessor(RiskConfig(
        ego_lane_fraction=zones.get("ego_lane_fraction", 0.34),
        near_box_height_fraction=risk.get("near_box_height_fraction", 0.45),
        mid_box_height_fraction=risk.get("mid_box_height_fraction", 0.22),
        critical_score_threshold=risk.get("critical_score_threshold", 0.70),
        class_weight=risk.get("class_weight", {}),
        zone_weight=risk.get("zone_weight", {}),
        distance_weight=risk.get("distance_weight", {}),
    ))


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate full detection + risk pipeline")
    parser.add_argument("--scenarios", default="test/test_scenarios")
    parser.add_argument("--config", default="config/adas_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    detector = build_detector(cfg)
    risk_assessor = build_risk_assessor(cfg)

    scenario_files = sorted(Path(args.scenarios).glob("*.json"))
    if not scenario_files:
        print(f"No scenarios found in {args.scenarios}", file=sys.stderr)
        return 1

    passed = 0
    for scenario_path in scenario_files:
        with open(scenario_path) as f:
            data = json.load(f)

        frame = cv2.imread(data["image"])
        if frame is None:
            print(f"[{scenario_path.name}] SKIP — could not read {data['image']}")
            continue

        detections = detector.detect(frame)
        scored = risk_assessor.assess(detections, (frame.shape[1], frame.shape[0]))
        critical = RiskAssessor.select_critical(scored)

        observed_alert = "CRITICAL" if critical else (
            "MODERATE" if any(o.level == RiskLevel.MODERATE for o in scored) else
            ("LOW" if scored else "NONE")
        )
        expected_alert = data.get("expected_alert")

        status = "N/A"
        if expected_alert is not None:
            status = "PASS" if observed_alert == expected_alert else "FAIL"
            if status == "PASS":
                passed += 1

        print(f"\n[{scenario_path.name}] {data['image']}")
        print(f"  detections: {len(detections)} | scored: {len(scored)} | "
              f"critical: {len(critical)}")
        for o in scored:
            print(f"    - {o.detection.class_name:14s} conf={o.detection.confidence:.2f} "
                  f"zone={o.zone.value:10s} prox={o.proximity.value:4s} "
                  f"risk={o.risk_score:.2f} -> {o.level.value}")
        if expected_alert is not None:
            print(f"  expected_alert={expected_alert} observed_alert={observed_alert} -> {status}")

    if any("expected_alert" in json.load(open(p)) for p in scenario_files):
        total_with_expectation = sum(
            1 for p in scenario_files if "expected_alert" in json.load(open(p))
        )
        print(f"\n{passed}/{total_with_expectation} scenarios matched expected alert level")

    return 0


if __name__ == "__main__":
    sys.exit(main())
