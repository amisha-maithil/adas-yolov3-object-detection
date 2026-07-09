#!/usr/bin/env python3
"""
tune_thresholds.py
Sweeps detection.confidence_threshold and detection.nms_threshold against a
set of annotated test scenarios (test/test_scenarios/*.json) and reports
precision/recall/F1 per threshold combination, writing results to
results/threshold_sweep.csv and, if matplotlib is available, a P/R plot.

This is the tool used to arrive at the defaults baked into
config/adas_config.yaml (confidence=0.45, nms=0.40) — rerun it whenever the
model, camera, or target scenario mix changes.

Usage:
    python3 scripts/tune_thresholds.py \
        --scenarios test/test_scenarios \
        --config config/adas_config.yaml \
        --conf-range 0.25 0.75 0.05 \
        --nms-range 0.30 0.60 0.10

Ground-truth format (test/test_scenarios/*.json):
{
  "image": "data/sample_images/scene1.jpg",
  "objects": [
    {"class": "person", "box": [x, y, w, h]},
    {"class": "car", "box": [x, y, w, h]}
  ]
}

Matching uses IoU >= 0.5 between a detection and a ground-truth box of the
same class (standard PASCAL-VOC-style criterion).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from detector import Detector, DetectorConfig  # noqa: E402
from utils import load_config  # noqa: E402


@dataclass
class GroundTruthObject:
    class_name: str
    box: Tuple[int, int, int, int]


@dataclass
class Scenario:
    image_path: str
    objects: List[GroundTruthObject]


def iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    union_area = aw * ah + bw * bh - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def load_scenarios(scenarios_dir: str) -> List[Scenario]:
    scenarios = []
    for json_path in sorted(Path(scenarios_dir).glob("*.json")):
        with open(json_path) as f:
            data = json.load(f)
        objects = [GroundTruthObject(o["class"], tuple(o["box"])) for o in data["objects"]]
        scenarios.append(Scenario(data["image"], objects))
    return scenarios


def evaluate(detector: Detector, scenarios: List[Scenario], iou_threshold: float = 0.5):
    tp = fp = fn = 0

    for scenario in scenarios:
        frame = cv2.imread(scenario.image_path)
        if frame is None:
            print(f"  [warn] could not read {scenario.image_path}, skipping", file=sys.stderr)
            continue

        detections = detector.detect(frame)
        matched_gt = set()

        for det in detections:
            best_iou, best_idx = 0.0, -1
            for i, gt in enumerate(scenario.objects):
                if i in matched_gt or gt.class_name != det.class_name:
                    continue
                score = iou(det.box, gt.box)
                if score > best_iou:
                    best_iou, best_idx = score, i

            if best_iou >= iou_threshold:
                tp += 1
                matched_gt.add(best_idx)
            else:
                fp += 1

        fn += len(scenario.objects) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def frange(start: float, stop: float, step: float) -> List[float]:
    vals = []
    v = start
    while v <= stop + 1e-9:
        vals.append(round(v, 4))
        v += step
    return vals


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep YOLOv3 detection thresholds")
    parser.add_argument("--scenarios", default="test/test_scenarios")
    parser.add_argument("--config", default="config/adas_config.yaml")
    parser.add_argument("--conf-range", nargs=3, type=float, default=[0.25, 0.75, 0.05],
                         metavar=("MIN", "MAX", "STEP"))
    parser.add_argument("--nms-range", nargs=3, type=float, default=[0.30, 0.60, 0.10],
                         metavar=("MIN", "MAX", "STEP"))
    parser.add_argument("--output", default="results/threshold_sweep.csv")
    args = parser.parse_args()

    cfg = load_config(args.config)
    scenarios = load_scenarios(args.scenarios)
    if not scenarios:
        print(f"No ground-truth scenarios found in {args.scenarios}. "
              f"Add *.json files (see module docstring for schema).", file=sys.stderr)
        return 1
    print(f"Loaded {len(scenarios)} test scenario(s) from {args.scenarios}")

    conf_values = frange(*args.conf_range)
    nms_values = frange(*args.nms_range)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for conf in conf_values:
        for nms in nms_values:
            det_cfg = DetectorConfig(
                cfg_path=cfg["model"]["cfg_path"],
                weights_path=cfg["model"]["weights_path"],
                names_path=cfg["model"]["names_path"],
                input_width=cfg["model"].get("input_width", 416),
                input_height=cfg["model"].get("input_height", 416),
                confidence_threshold=conf,
                nms_threshold=nms,
            )
            detector = Detector(det_cfg)
            metrics = evaluate(detector, scenarios)
            rows.append({"confidence_threshold": conf, "nms_threshold": nms, **metrics})
            print(f"  conf={conf:.2f} nms={nms:.2f} -> "
                  f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1']:.3f}")

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote sweep results to {args.output}")

    best = max(rows, key=lambda r: r["f1"])
    print(f"\nBest F1: conf={best['confidence_threshold']:.2f} "
          f"nms={best['nms_threshold']:.2f} -> "
          f"P={best['precision']:.3f} R={best['recall']:.3f} F1={best['f1']:.3f}")

    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 5))
        for nms in nms_values:
            subset = [r for r in rows if r["nms_threshold"] == nms]
            subset.sort(key=lambda r: r["confidence_threshold"])
            ax.plot([r["confidence_threshold"] for r in subset],
                    [r["f1"] for r in subset], marker="o", label=f"nms={nms:.2f}")
        ax.set_xlabel("Confidence threshold")
        ax.set_ylabel("F1 score")
        ax.set_title("Threshold sweep: F1 vs confidence threshold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plot_path = Path(args.output).with_suffix(".png")
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        print(f"Wrote sweep plot to {plot_path}")
    except ImportError:
        pass

    return 0


if __name__ == "__main__":
    sys.exit(main())
