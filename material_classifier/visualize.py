"""
Draws detection results (bounding box, label, confidence) onto a copy of
the source image, for visual inspection of what classify_image() found.
"""

from __future__ import annotations

from typing import List

import cv2
import numpy as np

from material_classifier.pipeline import DetectedObject

# One fixed color per label so results are visually consistent across runs.
LABEL_COLORS_BGR = {
    "plastic": (60, 60, 220),
    "metal": (180, 180, 180),
    "glass": (180, 90, 180),
    "paper_cardboard": (60, 120, 170),
}
DEFAULT_COLOR_BGR = (255, 255, 255)


def draw_detections(image_bgr: np.ndarray, detections: List[DetectedObject]) -> np.ndarray:
    """Return a copy of `image_bgr` with each detection's bounding box and
    a "label conf%" caption drawn on top."""
    annotated = image_bgr.copy()
    for det in detections:
        color = LABEL_COLORS_BGR.get(det.label, DEFAULT_COLOR_BGR)
        x0, y0, x1, y1 = det.bbox
        cv2.rectangle(annotated, (x0, y0), (x1, y1), color, 2)

        caption = f"{det.label} {det.confidence * 100:.0f}%"
        (text_w, text_h), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        label_y0 = max(0, y0 - text_h - baseline - 4)
        cv2.rectangle(annotated, (x0, label_y0), (x0 + text_w + 6, label_y0 + text_h + baseline + 4), color, -1)
        text_color = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)
        cv2.putText(annotated, caption, (x0 + 3, label_y0 + text_h + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 1, cv2.LINE_AA)

    return annotated
