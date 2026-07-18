"""
Stage 3 — Grasp-point estimation.

Two strategies are used depending on the target object's material class
(see config.settings.GRASP_STRATEGY and Section 3.2 of the report):

  * "keypoint" — bottles, cans, and jars have a predetermined, class-specific
    grasp region (bottle neck, can body mid-section, jar rim) located by a
    YOLO model fine-tuned on manually labeled keypoint boxes, following the
    same approach used for utensil necks and mug handles in the original
    dish-sorting system.

  * "edge" — cardboard and paper do not have a consistent anatomical grasp
    feature, so a graspable edge is located with Canny edge detection,
    matching the technique used for plates and bowls in the original system.
    The edge closest to the object's accessibility-ranked "highest" point
    (see perception/accessibility.py) is selected.

This module's edge-detection path only depends on OpenCV and numpy and can
run standalone; the keypoint path depends on `ultralytics` like
perception/classification.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config.settings import EdgeDetectionConfig, GraspDetectionConfig, MaterialClass, GRASP_STRATEGY, DEFAULT_CONFIG
from perception.classification import Detection


@dataclass
class GraspPoint:
    """A single candidate (or selected) grasp location, in pixel coordinates."""
    x_px: float
    y_px: float
    confidence: float
    strategy: str  # "keypoint" or "edge"


class KeypointGraspDetector:
    """YOLO-based detector for predetermined class-specific grasp keypoints."""

    def __init__(self, cfg: GraspDetectionConfig = DEFAULT_CONFIG.grasp):
        self.cfg = cfg
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The 'ultralytics' package is required for KeypointGraspDetector."
            ) from exc
        self._model = YOLO(self.cfg.model_weights)

    def detect(self, frame: np.ndarray, roi: Detection) -> Optional[GraspPoint]:
        """
        Search for a grasp keypoint within (a small margin around) the
        bounding box of `roi`. Returns the highest-confidence match, or
        None if no keypoint above the confidence threshold was found.
        """
        self._load_model()
        x_min, y_min, x_max, y_max = [int(round(v)) for v in roi.bbox]
        pad = int(0.1 * max(roi.width_px, roi.height_px))
        x_min, y_min = max(x_min - pad, 0), max(y_min - pad, 0)
        x_max = min(x_max + pad, frame.shape[1])
        y_max = min(y_max + pad, frame.shape[0])
        crop = frame[y_min:y_max, x_min:x_max]
        if crop.size == 0:
            return None

        results = self._model.predict(source=crop, conf=self.cfg.confidence_threshold, verbose=False)
        best = None
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                conf = float(box.conf.item())
                if best is not None and conf <= best.confidence:
                    continue
                cx, cy, _, _ = box.xywh[0].tolist()
                best = GraspPoint(
                    x_px=x_min + cx,
                    y_px=y_min + cy,
                    confidence=conf,
                    strategy="keypoint",
                )
        return best


def detect_edges(
    frame_gray: np.ndarray,
    cfg: EdgeDetectionConfig = DEFAULT_CONFIG.edges,
) -> np.ndarray:
    """
    Canny edge detection with the same four-step pipeline described in
    Section 5.9 of the report: Gaussian blur (noise reduction) -> Sobel
    gradient magnitude/direction -> non-maximum suppression -> hysteresis
    thresholding. The first and last steps are exposed as tunable
    parameters because they had the largest effect on edge quality when
    the technique was evaluated on plates and bowls in the original system.
    """
    k = cfg.gaussian_blur_kernel
    blurred = cv2.GaussianBlur(frame_gray, (k, k), 0)
    edges = cv2.Canny(blurred, cfg.canny_low_threshold, cfg.canny_high_threshold)
    return edges


def select_edge_grasp_point(
    frame_gray: np.ndarray,
    roi: Detection,
    depth_map: Optional[np.ndarray] = None,
    cfg: EdgeDetectionConfig = DEFAULT_CONFIG.edges,
) -> Optional[GraspPoint]:
    """
    Find a graspable edge point for a flat/irregular object (cardboard,
    paper) within its bounding box.

    If a depth map is supplied, the edge pixel with the highest (closest)
    depth value is chosen, mirroring the "highest point on the edge" logic
    used for plates and bowls in the original system. Otherwise, the edge
    pixel closest to the bounding box centroid is chosen as a reasonable
    default grasp location.
    """
    x_min, y_min, x_max, y_max = [int(round(v)) for v in roi.bbox]
    x_min, y_min = max(x_min, 0), max(y_min, 0)
    x_max = min(x_max, frame_gray.shape[1])
    y_max = min(y_max, frame_gray.shape[0])
    crop = frame_gray[y_min:y_max, x_min:x_max]
    if crop.size == 0:
        return None

    edges = detect_edges(crop, cfg)
    ys, xs = np.nonzero(edges)
    if xs.size == 0:
        return None

    if depth_map is not None:
        depth_crop = depth_map[y_min:y_max, x_min:x_max]
        edge_depths = depth_crop[ys, xs]
        best_idx = int(np.argmax(edge_depths))
    else:
        cx, cy = crop.shape[1] / 2.0, crop.shape[0] / 2.0
        dists = (xs - cx) ** 2 + (ys - cy) ** 2
        best_idx = int(np.argmin(dists))

    px, py = xs[best_idx], ys[best_idx]
    edge_density = float(xs.size) / float(edges.size)
    confidence = min(1.0, edge_density * 10.0)  # heuristic confidence proxy

    return GraspPoint(
        x_px=x_min + px,
        y_px=y_min + py,
        confidence=confidence,
        strategy="edge",
    )


def estimate_grasp_point(
    frame: np.ndarray,
    roi: Detection,
    depth_map: Optional[np.ndarray] = None,
    keypoint_detector: Optional[KeypointGraspDetector] = None,
    edge_cfg: EdgeDetectionConfig = DEFAULT_CONFIG.edges,
) -> Optional[GraspPoint]:
    """
    Top-level dispatcher: routes to the keypoint or edge strategy based on
    `roi.material`, per config.settings.GRASP_STRATEGY.
    """
    strategy = GRASP_STRATEGY[roi.material]

    if strategy == "keypoint":
        detector = keypoint_detector or KeypointGraspDetector()
        point = detector.detect(frame, roi)
        if point is not None:
            return point
        # Fall through to edge detection if no keypoint was found — this
        # implements the "try the second-registered highest object" style
        # fallback discussed as a limitation of the original system, applied
        # here at the grasp-point level rather than the object level.

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return select_edge_grasp_point(gray, roi, depth_map, edge_cfg)
