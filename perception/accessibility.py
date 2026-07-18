"""
Stage 2 — Accessibility ranking.

Determines which detected object should be picked next. Unlike the
dishwasher-arm system this design is based on (which simply picked the
*tallest* object), recyclables are frequently crumpled or nested inside one
another, so height alone is an unreliable proxy for "easy to grasp". This
module combines MiDaS monocular depth estimation with a simple occlusion
penalty derived from bounding-box overlap to produce an accessibility score
per detected object; the highest-scoring object is picked next.

Requires: torch, timm (MiDaS dependencies: `pip install torch timm`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from config.settings import DepthConfig, DEFAULT_CONFIG
from perception.classification import Detection


@dataclass
class RankedDetection:
    detection: Detection
    depth_score: float          # higher = closer to camera / less buried
    occlusion_penalty: float    # higher = more overlapped by neighbors
    accessibility_score: float  # combined score used for ranking


class DepthEstimator:
    """Wraps a pretrained MiDaS model for monocular depth estimation."""

    def __init__(self, cfg: DepthConfig = DEFAULT_CONFIG.depth):
        self.cfg = cfg
        self._model = None
        self._transform = None
        self._device = None

    def _load_model(self):
        if self._model is not None:
            return
        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "PyTorch is required for DepthEstimator. Install it with "
                "`pip install torch`."
            ) from exc

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = torch.hub.load("intel-isl/MiDaS", self.cfg.model_type)
        self._model.to(self._device).eval()

        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        self._transform = (
            midas_transforms.dpt_transform
            if "DPT" in self.cfg.model_type
            else midas_transforms.small_transform
        )

    def estimate(self, frame_rgb: np.ndarray) -> np.ndarray:
        """
        Compute a per-pixel relative depth map for an RGB frame.

        Returns
        -------
        np.ndarray
            HxW float32 array. Larger values indicate points *closer* to
            the camera, matching MiDaS's inverse-depth convention.
        """
        self._load_model()
        import torch

        input_batch = self._transform(frame_rgb).to(self._device)
        with torch.no_grad():
            prediction = self._model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame_rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        return prediction.cpu().numpy()


def _bbox_iou(box_a: tuple, box_b: tuple) -> float:
    """Same IoU definition used in classification.non_max_suppress_iou."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w, inter_h = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def compute_occlusion_penalty(target: Detection, others: List[Detection]) -> float:
    """
    Penalty in [0, 1] representing how much a target object's bounding box
    overlaps with its neighbors. A can nested inside a bowl-shaped bit of
    packaging will have high overlap with the objects around it even if its
    own depth reading looks "high"; the accessibility score in `rank_objects`
    discounts such objects in favor of ones with a clear approach path.
    """
    if not others:
        return 0.0
    ious = [_bbox_iou(target.bbox, other.bbox) for other in others if other is not target]
    return max(ious) if ious else 0.0


def rank_objects(
    detections: List[Detection],
    depth_map: np.ndarray,
    cfg: DepthConfig = DEFAULT_CONFIG.depth,
) -> List[RankedDetection]:
    """
    Score and sort detections by accessibility, most accessible first.

    accessibility_score = normalized_depth - penalty_weight * occlusion_penalty

    where normalized_depth is the median MiDaS depth value inside each
    object's bounding box, rescaled to [0, 1] across the current frame's
    detections so that the penalty weight is comparable across scenes with
    different absolute depth ranges.
    """
    if not detections:
        return []

    raw_depths = []
    for det in detections:
        x_min, y_min, x_max, y_max = [int(round(v)) for v in det.bbox]
        x_min, y_min = max(x_min, 0), max(y_min, 0)
        x_max = min(x_max, depth_map.shape[1] - 1)
        y_max = min(y_max, depth_map.shape[0] - 1)
        patch = depth_map[y_min:y_max, x_min:x_max]
        raw_depths.append(float(np.median(patch)) if patch.size else 0.0)

    depth_arr = np.array(raw_depths, dtype=np.float64)
    depth_min, depth_max = depth_arr.min(), depth_arr.max()
    span = depth_max - depth_min
    normalized = (depth_arr - depth_min) / span if span > 1e-8 else np.zeros_like(depth_arr)

    ranked = []
    for det, depth_score in zip(detections, normalized):
        penalty = compute_occlusion_penalty(det, detections)
        score = float(depth_score) - cfg.occlusion_penalty_weight * penalty
        ranked.append(
            RankedDetection(
                detection=det,
                depth_score=float(depth_score),
                occlusion_penalty=penalty,
                accessibility_score=score,
            )
        )

    ranked.sort(key=lambda r: r.accessibility_score, reverse=True)
    return ranked


def select_next_object(
    detections: List[Detection],
    depth_map: np.ndarray,
    cfg: DepthConfig = DEFAULT_CONFIG.depth,
) -> Optional[RankedDetection]:
    """Convenience wrapper: return only the single best object to pick next."""
    ranked = rank_objects(detections, depth_map, cfg)
    return ranked[0] if ranked else None
