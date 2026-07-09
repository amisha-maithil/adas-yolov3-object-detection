"""
detector.py
YOLOv3 object detector wrapper built on OpenCV's DNN module.

This is the Python counterpart to include/Detector.hpp + src/Detector.cpp —
same decoding math, same NMS behavior — kept as a separate implementation so
the pipeline can be exercised quickly for prototyping / threshold tuning
without a C++ rebuild, while the C++ pipeline is the deployable target.
"""
from __future__ import annotations

import dataclasses
from typing import List, Optional, Sequence, Set

import cv2
import numpy as np


@dataclasses.dataclass
class Detection:
    box: tuple            # (x, y, w, h) in original-frame pixel coords
    class_id: int
    class_name: str
    confidence: float


@dataclasses.dataclass
class DetectorConfig:
    cfg_path: str
    weights_path: str
    names_path: str
    input_width: int = 416
    input_height: int = 416
    scale: float = 1.0 / 255.0
    swap_rb: bool = True
    use_cuda: bool = False
    confidence_threshold: float = 0.45
    nms_threshold: float = 0.40
    min_box_area_px: int = 400


class Detector:
    """Loads a Darknet YOLOv3 model and runs inference frame-by-frame."""

    def __init__(self, config: DetectorConfig):
        self.config = config
        self.net = cv2.dnn.readNetFromDarknet(config.cfg_path, config.weights_path)
        if self.net.empty():
            raise RuntimeError(
                f"Detector: failed to load Darknet model from cfg='{config.cfg_path}' "
                f"weights='{config.weights_path}'"
            )

        if config.use_cuda:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        else:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        self.class_names: List[str] = self._load_class_names(config.names_path)
        self._output_layers: List[str] = self._get_output_layer_names()
        self._class_filter: Optional[Set[str]] = None

    @staticmethod
    def _load_class_names(path: str) -> List[str]:
        with open(path, "r") as f:
            return [line.strip() for line in f if line.strip()]

    def _get_output_layer_names(self) -> List[str]:
        layer_names = self.net.getLayerNames()
        out_layers = self.net.getUnconnectedOutLayers()
        # OpenCV >= 4.5.4 returns a flat array; older versions return nested.
        out_layers = np.array(out_layers).flatten()
        return [layer_names[i - 1] for i in out_layers]

    def set_class_filter(self, allowed_classes: Optional[Sequence[str]]) -> None:
        """Restrict output to a whitelist of class names, e.g. ADAS-relevant
        classes only. Pass None to disable filtering."""
        self._class_filter = set(allowed_classes) if allowed_classes else None

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if frame is None or frame.size == 0:
            return []

        frame_h, frame_w = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame,
            self.config.scale,
            (self.config.input_width, self.config.input_height),
            (0, 0, 0),
            swapRB=self.config.swap_rb,
            crop=False,
        )
        self.net.setInput(blob)
        outputs = self.net.forward(self._output_layers)

        boxes, confidences, class_ids = [], [], []

        for output in outputs:
            # output rows: [cx, cy, w, h, objectness, class_scores...]
            objectness = output[:, 4]
            class_scores = output[:, 5:]
            best_class_ids = np.argmax(class_scores, axis=1)
            best_class_scores = class_scores[np.arange(len(class_scores)), best_class_ids]
            confs = objectness * best_class_scores

            keep = confs >= self.config.confidence_threshold
            for row, class_id, conf in zip(output[keep], best_class_ids[keep], confs[keep]):
                cx, cy, w, h = row[0:4]
                cx *= frame_w
                cy *= frame_h
                w *= frame_w
                h *= frame_h
                left = int(cx - w / 2)
                top = int(cy - h / 2)
                boxes.append([left, top, int(w), int(h)])
                confidences.append(float(conf))
                class_ids.append(int(class_id))

        if not boxes:
            return []

        indices = cv2.dnn.NMSBoxes(
            boxes, confidences, self.config.confidence_threshold, self.config.nms_threshold
        )
        indices = np.array(indices).flatten() if len(indices) > 0 else []

        results: List[Detection] = []
        for idx in indices:
            x, y, w, h = boxes[idx]
            # clamp to frame bounds
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(frame_w, x + w), min(frame_h, y + h)
            w_clamped, h_clamped = max(0, x1 - x0), max(0, y1 - y0)

            if w_clamped * h_clamped < self.config.min_box_area_px:
                continue

            class_id = class_ids[idx]
            class_name = (
                self.class_names[class_id] if 0 <= class_id < len(self.class_names) else "unknown"
            )

            if self._class_filter is not None and class_name not in self._class_filter:
                continue

            results.append(
                Detection(
                    box=(x0, y0, w_clamped, h_clamped),
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidences[idx],
                )
            )

        results.sort(key=lambda d: d.confidence, reverse=True)
        return results
