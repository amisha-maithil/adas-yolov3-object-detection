"""
utils.py
Config loading, drawing, and CSV logging helpers shared by the Python
pipeline scripts.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

import cv2
import yaml

from risk_assessment import RiskAssessedObject, RiskLevel


def load_config(path: str) -> Dict[str, Any]:
    """Full YAML load — the Python side has PyYAML available, unlike the
    dependency-free C++ SimpleConfig reader, so this reads
    config/adas_config.yaml directly with no flattening needed."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


_RISK_COLOR_BGR = {
    RiskLevel.CRITICAL: (0, 0, 255),    # red
    RiskLevel.MODERATE: (0, 165, 255),  # orange
    RiskLevel.LOW: (0, 200, 0),         # green
}


def draw_risk_assessed_object(frame, obj: RiskAssessedObject) -> None:
    x, y, w, h = obj.detection.box
    color = _RISK_COLOR_BGR[obj.level]

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    label = (
        f"{obj.detection.class_name} {int(obj.detection.confidence * 100)}% | "
        f"{obj.proximity.value} | risk={obj.risk_score:.2f}"
    )
    (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    text_origin = (x, max(0, y - 6))

    cv2.rectangle(
        frame,
        (text_origin[0], text_origin[1] + baseline + 4),
        (text_origin[0] + text_w, text_origin[1] - text_h - 4),
        color,
        cv2.FILLED,
    )
    cv2.putText(frame, label, text_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)


class CsvLogger:
    """Appends one row per detection to a CSV log for offline analysis /
    threshold tuning."""

    FIELDS = [
        "frame_id", "class", "confidence", "zone", "proximity",
        "risk_score", "risk_level", "box_x", "box_y", "box_w", "box_h",
    ]

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.FIELDS)

    def log_frame(self, frame_id: int, objects: List[RiskAssessedObject]) -> None:
        for o in objects:
            x, y, w, h = o.detection.box
            self._writer.writerow([
                frame_id, o.detection.class_name, f"{o.detection.confidence:.4f}",
                o.zone.value, o.proximity.value, f"{o.risk_score:.4f}", o.level.value,
                x, y, w, h,
            ])
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
