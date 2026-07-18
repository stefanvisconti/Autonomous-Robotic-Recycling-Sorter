"""
Optional real detection backend: a YOLO model fine-tuned directly on the
four material classes (plastic, metal, glass, paper_cardboard), for use
once trained weights exist. This is the production path — classifier.py's
hand-specified color/texture/shape scoring is a transparent, no-training-
required placeholder for testing this program end-to-end before weights
exist, not a long-term substitute for a trained detector (see this
package's README).

Structurally this mirrors perception/classification.py's
RecyclableClassifier: the model is loaded lazily (only when `detect()` is
actually called, not at import time) so that importing this module never
fails just because `ultralytics` isn't installed or a checkpoint doesn't
exist yet — the same lazy-import contract the rest of this project follows
(see tests/test_import_safety.py in the main project for why this matters).

Requires: ultralytics>=8.0 (`pip install ultralytics`), plus a checkpoint
fine-tuned on these four classes (not included here — see README.md for
suggested training data sources, matching Section 5.1 of the report).
"""

from __future__ import annotations

from typing import List

import numpy as np

from material_classifier.pipeline import DetectedObject
from material_classifier.classifier import MATERIAL_LABELS


class YoloMaterialClassifier:
    def __init__(self, weights_path: str, confidence_threshold: float = 0.35, iou_threshold: float = 0.45):
        self.weights_path = weights_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "The 'ultralytics' package is required for YoloMaterialClassifier. "
                "Install it with `pip install ultralytics`, or use classifier.py's "
                "classify_region (via pipeline.classify_image) instead, which needs "
                "no trained weights."
            ) from exc
        self._model = YOLO(self.weights_path)

    def detect(self, image_bgr: np.ndarray) -> List[DetectedObject]:
        """
        Run the fine-tuned YOLO model and return one DetectedObject per
        detection, in the same shape pipeline.classify_image() returns,
        so the two backends are interchangeable to any calling code
        (including classify_image_cli.py's --backend flag).
        """
        self._load_model()
        results = self._model.predict(
            source=image_bgr,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )

        detections: List[DetectedObject] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            names = result.names
            for box in boxes:
                cls_idx = int(box.cls.item())
                label = names[cls_idx]
                if label not in MATERIAL_LABELS:
                    continue  # a checkpoint trained on extra classes; ignore anything unexpected
                confidence = float(box.conf.item())
                x0, y0, x1, y1 = [int(v) for v in box.xyxy[0].tolist()]

                # A single-label detector still needs to report a full
                # distribution to match DetectedObject.scores' shape; put
                # all remaining probability mass on "no other class".
                scores = {lbl: 0.0 for lbl in MATERIAL_LABELS}
                scores[label] = confidence

                detections.append(DetectedObject(
                    bbox=(x0, y0, x1, y1),
                    label=label,
                    confidence=confidence,
                    scores=scores,
                    pixel_count=max(0, (x1 - x0) * (y1 - y0)),
                ))
        return detections
