"""
Stage 1 — Object classification.

Wraps a YOLO-family detector (YOLOv8/YOLOv7 architecture) fine-tuned on a
combination of TACO, ZeroWaste, and a small manually labeled dataset of the
five target recyclable classes (see Section 5.1 of the report). The wrapper
is intentionally thin: all the interesting behavior lives in the fine-tuned
weights, not in this file. It exists so the rest of the pipeline can depend
on a stable `Detection` interface regardless of which detector backend is
swapped in later.

Requires: ultralytics>=8.0 (`pip install ultralytics`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from config.settings import DetectionConfig, MaterialClass, DEFAULT_CONFIG


@dataclass
class Detection:
    """A single detected object."""
    material: MaterialClass
    confidence: float
    # Axis-aligned bounding box in pixel coordinates: (x_min, y_min, x_max, y_max)
    bbox: tuple
    # Pixel coordinates of the bounding box center, cached for convenience.
    @property
    def center_px(self) -> tuple:
        x_min, y_min, x_max, y_max = self.bbox
        return ((x_min + x_max) / 2.0, (y_min + y_max) / 2.0)

    @property
    def width_px(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height_px(self) -> float:
        return self.bbox[3] - self.bbox[1]


class RecyclableClassifier:
    """
    Thin wrapper around a fine-tuned YOLO model for detecting and
    classifying recyclable objects in an overhead RGB frame.
    """

    def __init__(self, cfg: DetectionConfig = DEFAULT_CONFIG.detection):
        self.cfg = cfg
        self._model = None  # lazily loaded to keep import-time cheap

    def _load_model(self):
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "The 'ultralytics' package is required for RecyclableClassifier. "
                "Install it with `pip install ultralytics`."
            ) from exc
        self._model = YOLO(self.cfg.model_weights)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run detection + classification on a single BGR image frame.

        Parameters
        ----------
        frame : np.ndarray
            HxWx3 BGR image, as returned by cv2.VideoCapture or cv2.imread.

        Returns
        -------
        List[Detection]
            One entry per detected object above the configured confidence
            threshold, with overlapping duplicate boxes suppressed via IoU
            (handled internally by the YOLO model's NMS step).
        """
        self._load_model()
        results = self._model.predict(
            source=frame,
            conf=self.cfg.confidence_threshold,
            iou=self.cfg.iou_threshold,
            verbose=False,
        )

        detections: List[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_idx = int(box.cls.item())
                conf = float(box.conf.item())
                x_min, y_min, x_max, y_max = box.xyxy[0].tolist()
                material = MaterialClass(self.cfg.class_names[cls_idx])
                detections.append(
                    Detection(
                        material=material,
                        confidence=conf,
                        bbox=(x_min, y_min, x_max, y_max),
                    )
                )
        return detections


def non_max_suppress_iou(detections: List[Detection], iou_threshold: float) -> List[Detection]:
    """
    Standalone IoU-based non-max suppression, provided for cases where a
    detector backend does not already apply NMS internally (e.g. combining
    detections from two separate model passes).

    IoU is computed as area(intersection) / area(union), matching the
    definition used during YOLO's own bounding-box regression step.
    """
    if not detections:
        return []

    boxes = np.array([d.bbox for d in detections])
    scores = np.array([d.confidence for d in detections])
    order = scores.argsort()[::-1]

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        intersection = inter_w * inter_h
        union = areas[i] + areas[order[1:]] - intersection
        iou = np.where(union > 0, intersection / union, 0.0)

        remaining = np.where(iou <= iou_threshold)[0]
        order = order[remaining + 1]

    return [detections[i] for i in keep]
