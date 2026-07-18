"""
Top-level orchestration: given a full image, find every candidate object
and classify each one into plastic / metal / glass / paper_cardboard with
a confidence score.

This is the module other code should import from (`classify_image`); it
wires together segmentation.py (find candidate regions), features.py
(describe each region), and classifier.py (score each region) into a
single call, and is used by both classify_image_cli.py (the command-line
tool) and the test suite.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from material_classifier.segmentation import segment_objects
from material_classifier.features import extract_features
from material_classifier.classifier import classify_region


@dataclass
class DetectedObject:
    bbox: Tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max), pixels
    label: str                        # "plastic" | "metal" | "glass" | "paper_cardboard"
    confidence: float                 # winning class's confidence, 0-1
    scores: Dict[str, float]          # full confidence distribution over all 4 classes
    pixel_count: int                  # region size — useful for filtering tiny spurious detections


def classify_image(
    image_bgr: np.ndarray,
    min_area_px: int = 400,
    min_confidence: float = 0.0,
) -> List[DetectedObject]:
    """
    Detect and classify every candidate object in `image_bgr`.

    Parameters
    ----------
    min_area_px : int
        Passed through to segmentation.segment_objects; regions smaller
        than this are treated as noise and skipped entirely.
    min_confidence : float
        If set above 0, detections whose winning-class confidence falls
        below this threshold are dropped from the returned list (they are
        still computed, just filtered out) — useful for suppressing
        low-confidence, ambiguous regions in a noisy photo.

    Returns
    -------
    List[DetectedObject], one per segmented region that passed the
    min_confidence filter, in the order segmentation.segment_objects
    returned them (not sorted by confidence or position).
    """
    regions = segment_objects(image_bgr, min_area_px=min_area_px)

    detections = []
    for region in regions:
        features = extract_features(image_bgr, region.mask)
        result = classify_region(features)
        if result.confidence < min_confidence:
            continue
        detections.append(DetectedObject(
            bbox=region.bbox,
            label=result.label,
            confidence=result.confidence,
            scores=result.scores,
            pixel_count=features.pixel_count,
        ))
    return detections
