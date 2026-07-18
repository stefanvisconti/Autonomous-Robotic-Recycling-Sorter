"""
Per-region visual feature extraction.

Given a full BGR image and a binary mask isolating one candidate object
(see segmentation.py), computes a small set of color/texture/shape
features that the classifier (classifier.py) uses to distinguish
plastic, metal, glass, and paper/cardboard. Every feature here is chosen
for a physically-motivated reason (see classifier.py's docstring for the
reasoning connecting each feature to each material), not fit to a specific
dataset — this is a transparent, explainable heuristic pipeline, not a
learned model.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RegionFeatures:
    """Normalized (roughly 0-1) visual features for one candidate object
    region. Everything is computed only over the region's mask, not the
    full image, so background pixels never leak into the measurement."""
    mean_hue: float           # 0-1, hue/180
    mean_saturation: float    # 0-1
    mean_value: float         # 0-1, brightness
    value_std: float          # 0-1, brightness variability ("busyness")
    saturation_std: float     # 0-1
    edge_density: float       # 0-1, fraction of region pixels on a Canny edge
    specular_ratio: float     # 0-1, fraction of near-maximum-brightness pixels
    dark_ratio: float         # 0-1, fraction of near-minimum-brightness pixels
    aspect_ratio: float       # >=1, long side / short side of the bounding box
    circularity: float        # 0-1, 1.0 = a perfect circle (4*pi*area/perimeter^2)
    solidity: float           # 0-1, area / convex-hull area
    extent: float             # 0-1, area / bounding-box area
    pixel_count: int          # region size, in pixels — used to gate tiny/noisy regions


def extract_features(image_bgr: np.ndarray, mask: np.ndarray) -> RegionFeatures:
    """
    Compute RegionFeatures for the single connected region described by
    `mask` (a uint8 0/255 array, same height/width as `image_bgr`).
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    mask_bool = mask > 0
    pixel_count = int(mask_bool.sum())
    if pixel_count == 0:
        raise ValueError("extract_features called with an empty mask.")

    h = hsv[:, :, 0][mask_bool].astype(np.float64)
    s = hsv[:, :, 1][mask_bool].astype(np.float64)
    v = hsv[:, :, 2][mask_bool].astype(np.float64)

    mean_hue = float(h.mean()) / 180.0
    mean_saturation = float(s.mean()) / 255.0
    mean_value = float(v.mean()) / 255.0
    saturation_std = float(s.std()) / 255.0
    value_std = float(v.std()) / 255.0

    specular_ratio = float(np.mean(v > 235))
    dark_ratio = float(np.mean(v < 40))

    # Edge density: run Canny over the whole image once (edges need
    # neighboring-pixel context, so this can't be computed from the masked
    # pixels alone), then measure what fraction of the *region's* pixels
    # landed on an edge.
    edges = cv2.Canny(gray, 60, 160)
    edge_density = float(np.mean(edges[mask_bool] > 0))

    # Shape descriptors, from the mask's largest contour.
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("extract_features: mask produced no contour.")
    contour = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, closed=True)
    x, y, w, h_box = cv2.boundingRect(contour)
    bbox_area = max(w * h_box, 1)
    hull = cv2.convexHull(contour)
    hull_area = max(cv2.contourArea(hull), 1.0)

    aspect_ratio = max(w, h_box) / max(1.0, min(w, h_box))
    circularity = float(np.clip((4 * np.pi * area) / max(perimeter ** 2, 1e-6), 0.0, 1.0))
    solidity = float(np.clip(area / hull_area, 0.0, 1.0))
    extent = float(np.clip(area / bbox_area, 0.0, 1.0))

    return RegionFeatures(
        mean_hue=mean_hue,
        mean_saturation=mean_saturation,
        mean_value=mean_value,
        value_std=value_std,
        saturation_std=saturation_std,
        edge_density=edge_density,
        specular_ratio=specular_ratio,
        dark_ratio=dark_ratio,
        aspect_ratio=float(aspect_ratio),
        circularity=circularity,
        solidity=solidity,
        extent=extent,
        pixel_count=pixel_count,
    )
