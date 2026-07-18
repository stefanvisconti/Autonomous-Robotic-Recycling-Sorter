"""
Object segmentation: finds candidate object regions in a full image.

Assumes a reasonably uniform, light background (matching the report's
"objects on a light-colored sink/table" setup — see Section 5.9 and the
original dish-sorting system's Canny/BLOB-based approach) — this is the
same assumption the rest of this project makes about the camera setup, not
a new restriction introduced here.

This is deliberately simple (Otsu threshold + contour extraction) rather
than a learned segmentation model: it needs no training data and no
network access, and is transparent about exactly what it does and why,
which matters for a heuristic pipeline meant to be a stand-in until a
trained detector (perception/classification.py, or yolo_backend.py in this
package) is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class CandidateRegion:
    """One segmented candidate object: its bounding box (in pixel
    coordinates) and a same-size binary mask (uint8, 0/255) selecting
    exactly its pixels within that box's parent image."""
    bbox: Tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max)
    mask: np.ndarray                 # full-image-sized mask, 0/255


def _box_overlap_ratio(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Intersection area over the *smaller* of the two boxes' areas (not
    IoU) -- this is what actually matters for "is one of these two pieces
    of the same over-segmented object", since two fragments of one object
    are often very different sizes (a small highlight sliver next to the
    object's main body), where standard IoU would stay low even though one
    box is almost entirely inside the other."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1, min(area_a, area_b))


def _segment_by_color_clustering(
    image_bgr: np.ndarray,
    min_area_px: int,
    max_area_fraction: float,
    n_clusters: int = 9,
    restrict_mask: "np.ndarray | None" = None,
) -> List[CandidateRegion]:
    """
    Fallback used when the background-subtraction path in segment_objects
    produces a region that's suspiciously large relative to the image --
    either because there's no usable background anywhere (an overhead
    photo of a mixed bin filling the entire frame, like input2.jpg), or
    because a single large object contains several smaller ones that are
    physically touching it, so background subtraction correctly finds no
    background *between* them (a recycling bin plus everything piled
    inside it, like input4.jpg). Either way, one region that's actually
    several different materials is not useful. This separates objects by
    *color* instead: recyclables piled together are usually strongly
    color-differentiated from whatever is touching them (a blue bottle
    against gold cans, a white milk jug against a brown glass bottle),
    even when there's no useful background contrast to lean on.

    Steps:
      1. Mean-shift filtering flattens each object's surface to a near-
         uniform color, smoothing away texture noise (specular ridges on
         a can, wrinkles on foil) that would otherwise fragment a single
         object into many tiny pieces.
      2. K-means clusters pixels by color in Lab space (perceptually more
         uniform than BGR/HSV for this purpose).
      3. Within each color cluster, connected components become candidate
         object pieces.
      4. Heavily-overlapping pieces (common when one object's shading
         gradient spans two adjacent color clusters) are merged.

    `restrict_mask`, if given, limits both the k-means fit and the output
    regions to pixels inside it -- e.g. the one oversized region being
    refined, so the cluster budget isn't spent distinguishing unrelated
    background (a wall, the ground) instead of the objects that actually
    need separating.

    This has no ground-truth background to validate against and will
    still merge same-colored touching objects (e.g. two adjacent gold
    cans) into one region -- it trades precision for turning "one useless
    blob" into "several dozen roughly object-shaped regions", which is
    the more useful failure mode when there's no clean background to key
    off between individual objects.
    """
    h, w = image_bgr.shape[:2]
    shifted = cv2.pyrMeanShiftFiltering(image_bgr, sp=18, sr=40)
    lab = cv2.cvtColor(shifted, cv2.COLOR_BGR2LAB).astype(np.float32)

    valid = restrict_mask > 0 if restrict_mask is not None else np.ones((h, w), dtype=bool)
    samples = lab[valid]
    if len(samples) < n_clusters:
        return []

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, sample_labels, _ = cv2.kmeans(
        samples, n_clusters, None, criteria, 6, cv2.KMEANS_PP_CENTERS
    )
    # Scatter the (masked) cluster assignments back into a full HxW image,
    # using an out-of-range sentinel (-1) for pixels outside restrict_mask.
    cluster_labels = np.full((h, w), -1, dtype=np.int32)
    cluster_labels[valid] = sample_labels.reshape(-1)
    valid_u8 = (valid.astype(np.uint8) * 255) if restrict_mask is not None else None

    image_area = h * w
    open_kernel = np.ones((5, 5), np.uint8)
    close_kernel = np.ones((9, 9), np.uint8)

    boxes: List[List[int]] = []
    masks: List[np.ndarray] = []
    for k in range(n_clusters):
        cluster_mask = (cluster_labels == k).astype(np.uint8) * 255
        cluster_mask = cv2.morphologyEx(cluster_mask, cv2.MORPH_OPEN, open_kernel)
        cluster_mask = cv2.morphologyEx(cluster_mask, cv2.MORPH_CLOSE, close_kernel)
        if valid_u8 is not None:
            # Morphological closing can bleed a few pixels past
            # restrict_mask's boundary; clip back to it so refined
            # sub-regions never claim pixels outside the region being
            # refined (e.g. onto a wall just outside the bin's outline).
            cluster_mask = cv2.bitwise_and(cluster_mask, valid_u8)

        n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(cluster_mask)
        for lbl in range(1, n_cc):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area_px or area > image_area * max_area_fraction:
                continue
            x, y, ww, hh = stats[lbl, 0], stats[lbl, 1], stats[lbl, 2], stats[lbl, 3]
            boxes.append([int(x), int(y), int(x + ww), int(y + hh)])
            masks.append((cc == lbl).astype(np.uint8) * 255)

    # Merge pieces that are mostly the same physical object split across
    # adjacent color clusters (see _box_overlap_ratio's docstring).
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            if boxes[i] is None:
                continue
            for j in range(i + 1, len(boxes)):
                if boxes[j] is None:
                    continue
                if _box_overlap_ratio(boxes[i], boxes[j]) > 0.55:
                    masks[i] = cv2.bitwise_or(masks[i], masks[j])
                    ys, xs = np.nonzero(masks[i])
                    boxes[i] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                    boxes[j] = None
                    masks[j] = None
                    merged = True
        boxes = [b for b in boxes if b is not None]
        masks = [m for m in masks if m is not None]

    return [
        CandidateRegion(bbox=(b[0], b[1], b[2], b[3]), mask=m)
        for b, m in zip(boxes, masks)
    ]


def segment_objects(
    image_bgr: np.ndarray,
    min_area_px: int = 400,
    max_area_fraction: float = 0.9,
    blur_kernel: int = 5,
    border_fraction: float = 0.03,
) -> List[CandidateRegion]:
    """
    Segment `image_bgr` into candidate object regions against its
    background.

    Parameters
    ----------
    min_area_px : int
        Contours smaller than this are treated as noise and discarded.
    max_area_fraction : float
        Contours covering more than this fraction of the whole image are
        discarded too — almost always the background itself getting
        picked up as a "region" rather than a real object (e.g. if the
        background isn't perfectly uniform).
    blur_kernel : int
        Gaussian blur kernel size applied before thresholding, to reduce
        noise-driven false contours; must be odd.
    border_fraction : float
        Fraction of the image's shorter dimension used as a border strip
        to estimate the background color (see below).

    This thresholds on each pixel's *color distance from the estimated
    background*, not on raw grayscale brightness. Splitting on raw
    brightness alone breaks down as soon as one object's brightness is
    only modestly different from the background while another object in
    the same frame is very different — a single global Otsu threshold
    ends up splitting between the two *objects* rather than between
    background and foreground, silently dropping the closer-to-background
    one. Measuring color distance from a sampled background color first
    (background estimated from a thin border strip, on the reasonable
    assumption that a photo's edges are more likely to be background than
    object) turns this into a cleaner, more reliably bimodal "close to
    background" vs. "different from background" split regardless of how
    bright or dark any individual object happens to be.
    """
    if blur_kernel > 1:
        k = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
        blurred = cv2.GaussianBlur(image_bgr, (k, k), 0)
    else:
        blurred = image_bgr

    h, w = blurred.shape[:2]
    bs = max(2, int(round(min(h, w) * border_fraction)))
    border_pixels = np.concatenate([
        blurred[:bs, :].reshape(-1, 3),
        blurred[-bs:, :].reshape(-1, 3),
        blurred[:, :bs].reshape(-1, 3),
        blurred[:, -bs:].reshape(-1, 3),
    ], axis=0)
    background_color = np.median(border_pixels, axis=0)

    diff = np.linalg.norm(blurred.astype(np.float32) - background_color.astype(np.float32), axis=2)
    diff_u8 = np.clip(diff, 0, 255).astype(np.uint8)
    _, thresh = cv2.threshold(diff_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological closing fills small holes/gaps inside an object's
    # silhouette without growing the region much.
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel)

    # A bright specular highlight (metal, glass) can sit close enough to a
    # light background color to split one physical object into two
    # separate contours (a gap tens of pixels wide — too wide for a small
    # closing kernel to bridge without also merging genuinely separate
    # nearby objects). Rather than using one large closing kernel
    # everywhere (which risks exactly that over-merging), dilate a
    # *copy* of the mask more aggressively purely to determine which
    # fragments belong to the same object, then intersect each grouped
    # region back with the original (non-dilated) mask so the final
    # per-object mask isn't inflated beyond the object's real pixels.
    group_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    grouped = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, group_kernel)

    group_contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    image_area = image_bgr.shape[0] * image_bgr.shape[1]
    regions = []
    for contour in group_contours:
        group_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(group_mask, [contour], -1, color=255, thickness=-1)
        # The true per-object mask is whatever of the *original* threshold
        # falls inside this grouped region — not the dilated group itself.
        mask = cv2.bitwise_and(thresh, group_mask)

        area = int(np.count_nonzero(mask))
        if area < min_area_px or area > image_area * max_area_fraction:
            continue
        ys, xs = np.nonzero(mask)
        x, y, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        regions.append(CandidateRegion(bbox=(x, y, x2, y2), mask=mask))

    return _refine_oversized_regions(image_bgr, regions, min_area_px, image_area)


def _refine_oversized_regions(
    image_bgr: np.ndarray,
    regions: List[CandidateRegion],
    min_area_px: int,
    image_area: int,
    oversized_fraction: float = 0.30,
) -> List[CandidateRegion]:
    """
    Background subtraction sometimes produces a region that's technically
    correct (no background gap exists between the pixels it grouped
    together) but still useless, because it's actually several different
    objects that happen to be touching: an overhead photo of a mixed bin
    with no visible background anywhere collapses into one whole-frame
    region (input2.jpg), and a recycling bin plus everything piled inside
    it collapses into one bin-shaped region even with a perfectly clean
    wall/floor background elsewhere in the frame (input4.jpg), since nothing
    separates the bin from its own contents.

    Any region covering more than `oversized_fraction` of the image gets a
    second pass: `_segment_by_color_clustering`, restricted to just that
    region's own pixels, so the k-means cluster budget is spent on the
    color variation *inside* the object instead of unrelated background
    elsewhere in the frame. If that finds multiple sub-regions, they
    replace the original region; otherwise the original is kept as-is
    (still the most honest answer available without a real background to
    split it against).
    """
    refined: List[CandidateRegion] = []
    for region in regions:
        area = int(np.count_nonzero(region.mask))
        if area <= oversized_fraction * image_area:
            refined.append(region)
            continue

        x1, y1, x2, y2 = region.bbox
        crop = image_bgr[y1:y2, x1:x2]
        crop_mask = region.mask[y1:y2, x1:x2]
        sub_regions = _segment_by_color_clustering(
            crop, min_area_px, max_area_fraction=0.9, restrict_mask=crop_mask
        )
        if len(sub_regions) < 2:
            refined.append(region)
            continue

        h, w = image_bgr.shape[:2]
        for sub in sub_regions:
            sx1, sy1, sx2, sy2 = sub.bbox
            full_mask = np.zeros((h, w), dtype=np.uint8)
            full_mask[y1:y2, x1:x2] = sub.mask
            refined.append(CandidateRegion(bbox=(x1 + sx1, y1 + sy1, x1 + sx2, y1 + sy2), mask=full_mask))

    return refined
