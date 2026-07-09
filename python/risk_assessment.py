"""
risk_assessment.py
Converts raw detections into a risk/criticality score for downstream ADAS
decision logic (object selection, forward-collision warning input).

Mirrors include/RiskAssessment.hpp + src/RiskAssessment.cpp — kept as a pure,
stateless module so it can be unit tested independently of the detector, and
reused directly by scripts/tune_thresholds.py and scripts/evaluate.py.
"""
from __future__ import annotations

import dataclasses
import enum
from typing import Dict, List, Tuple

from detector import Detection


class Zone(enum.Enum):
    EGO_LANE = "EGO_LANE"
    ADJACENT = "ADJACENT"
    PERIPHERAL = "PERIPHERAL"


class Proximity(enum.Enum):
    NEAR = "NEAR"
    MID = "MID"
    FAR = "FAR"


class RiskLevel(enum.Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    CRITICAL = "CRITICAL"


@dataclasses.dataclass
class RiskAssessedObject:
    detection: Detection
    zone: Zone
    proximity: Proximity
    risk_score: float
    level: RiskLevel


@dataclasses.dataclass
class RiskConfig:
    ego_lane_fraction: float = 0.34
    near_box_height_fraction: float = 0.45
    mid_box_height_fraction: float = 0.22
    critical_score_threshold: float = 0.70

    class_weight: Dict[str, float] = dataclasses.field(default_factory=lambda: {
        "person": 1.0, "bicycle": 0.85, "motorbike": 0.85,
        "car": 0.6, "bus": 0.7, "truck": 0.7, "train": 0.7,
        "traffic light": 0.2, "stop sign": 0.2,
    })
    zone_weight: Dict[str, float] = dataclasses.field(default_factory=lambda: {
        "ego_lane": 1.0, "adjacent": 0.55, "peripheral": 0.25,
    })
    distance_weight: Dict[str, float] = dataclasses.field(default_factory=lambda: {
        "near": 1.0, "mid": 0.55, "far": 0.25,
    })
    default_class_weight: float = 0.4


class RiskAssessor:
    """Stateless scorer: given a frame size and a set of detections, produces
    a risk-ranked object list."""

    def __init__(self, config: RiskConfig):
        self.config = config

    def _classify_zone(self, box: Tuple[int, int, int, int], frame_size: Tuple[int, int]) -> Zone:
        x, _, w, _ = box
        frame_w, _ = frame_size
        cx = x + w / 2.0
        frame_center = frame_w / 2.0
        half_band = (self.config.ego_lane_fraction * frame_w) / 2.0

        dist = abs(cx - frame_center)
        if dist <= half_band:
            return Zone.EGO_LANE
        if dist <= half_band * 2.2:
            return Zone.ADJACENT
        return Zone.PERIPHERAL

    def _classify_proximity(self, box: Tuple[int, int, int, int], frame_size: Tuple[int, int]) -> Proximity:
        _, _, _, h = box
        _, frame_h = frame_size
        height_fraction = h / frame_h
        if height_fraction >= self.config.near_box_height_fraction:
            return Proximity.NEAR
        if height_fraction >= self.config.mid_box_height_fraction:
            return Proximity.MID
        return Proximity.FAR

    def _class_weight_for(self, class_name: str) -> float:
        return self.config.class_weight.get(class_name, self.config.default_class_weight)

    def assess(self, detections: List[Detection], frame_size: Tuple[int, int]) -> List[RiskAssessedObject]:
        results: List[RiskAssessedObject] = []

        for det in detections:
            zone = self._classify_zone(det.box, frame_size)
            proximity = self._classify_proximity(det.box, frame_size)

            cw = self._class_weight_for(det.class_name)
            zw = self.config.zone_weight.get(zone.value.lower(), 0.5)
            dw = self.config.distance_weight.get(proximity.value.lower(), 0.5)

            # Weighted combination: class relevance * zone relevance *
            # proximity, scaled by detector confidence so a low-confidence
            # detection cannot alone trigger a CRITICAL alert.
            score = max(0.0, min(1.0, cw * zw * dw * det.confidence))

            if score >= self.config.critical_score_threshold:
                level = RiskLevel.CRITICAL
            elif score >= self.config.critical_score_threshold * 0.5:
                level = RiskLevel.MODERATE
            else:
                level = RiskLevel.LOW

            results.append(RiskAssessedObject(det, zone, proximity, score, level))

        results.sort(key=lambda o: o.risk_score, reverse=True)
        return results

    @staticmethod
    def select_critical(scored: List[RiskAssessedObject]) -> List[RiskAssessedObject]:
        """Returns only CRITICAL-level objects, already sorted by descending
        risk score — the list a collision-warning / braking-assist module
        would consume as its downstream object selection."""
        return [o for o in scored if o.level == RiskLevel.CRITICAL]
