"""
Stage 5 — Pixel-to-real-world coordinate mapping.

Converts a grasp point in image pixel coordinates into real-world (x, y)
coordinates relative to a fixed reference point, following the approach
described in Section 5.6 of the report:

  1. An ArUco marker of known physical size is detected in the frame; the
     ratio of its pixel side length to its known physical side length gives
     a pixel-to-centimeter conversion factor.
  2. A BLOB reference point (a black dot on a white background, or in this
     rigidly-mounted-camera design, a fixed pixel location calibrated once
     at setup time) anchors the coordinate system's origin.
  3. The target grasp point's pixel offset from the reference point is
     converted to centimeters using the ratio from step 1.

Because the camera is rigidly mounted at a fixed height (Section 2.3), the
z-coordinate is constant and does not need to be estimated per-frame,
consistent with the original system's approach.

Requires: opencv-contrib-python (for the `cv2.aruco` module)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from config.settings import CameraConfig, DEFAULT_CONFIG


@dataclass
class WorldPoint:
    """A point in real-world coordinates (centimeters), relative to the
    calibrated reference point, at the fixed camera height."""
    x_cm: float
    y_cm: float
    z_cm: float


_ARUCO_DICT_MAP = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
}


def detect_aruco_marker(
    frame_gray: np.ndarray,
    dictionary_name: str = "DICT_5X5_50",
) -> Optional[Tuple[np.ndarray, float]]:
    """
    Detect a single ArUco marker and return its four corner points (pixel
    coordinates, shape (4, 2)) along with its mean side length in pixels.
    Returns None if no marker was found.
    """
    aruco_dict = cv2.aruco.getPredefinedDictionary(_ARUCO_DICT_MAP[dictionary_name])
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    corners, ids, _ = detector.detectMarkers(frame_gray)
    if ids is None or len(corners) == 0:
        return None

    marker_corners = corners[0][0]  # (4, 2) — first detected marker
    side_lengths = [
        np.linalg.norm(marker_corners[i] - marker_corners[(i + 1) % 4])
        for i in range(4)
    ]
    mean_side_px = float(np.mean(side_lengths))
    return marker_corners, mean_side_px


def compute_pixel_to_cm_ratio(
    frame_gray: np.ndarray,
    cfg: CameraConfig = DEFAULT_CONFIG.camera,
) -> Optional[float]:
    """
    Return the number of centimeters represented by one pixel, computed
    from a detected ArUco marker of known physical side length. Returns
    None if no marker could be found in the frame.
    """
    result = detect_aruco_marker(frame_gray, cfg.aruco_dictionary)
    if result is None:
        return None
    _, mean_side_px = result
    if mean_side_px <= 0:
        return None
    return cfg.aruco_marker_length_cm / mean_side_px


def detect_reference_blob(
    frame_gray: np.ndarray,
    min_area_px: float = 20.0,
    max_area_px: float = 5000.0,
    expected_diameter_px: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    """
    Locate a black-dot reference marker (BLOB) on a light background and
    return its pixel centroid. Used to anchor the origin of the real-world
    coordinate system, as in the original system's calibration step.

    If `expected_diameter_px` is given (see CoordinateMapper.calibrate,
    which derives it from CameraConfig.reference_blob_diameter_cm and the
    already-computed pixel/cm ratio), the search area is narrowed to
    roughly half to double that expected size, and — if multiple
    candidates remain — the one closest to the expected size is chosen
    rather than simply the largest. This matters because any other
    sufficiently circular dark shape in the frame (e.g. a round object
    waiting to be sorted) can otherwise be mistaken for the reference dot.
    """
    params = cv2.SimpleBlobDetector_Params()
    params.filterByColor = True
    params.blobColor = 0  # dark blobs on a light background

    if expected_diameter_px is not None:
        expected_area = np.pi * (expected_diameter_px / 2.0) ** 2
        params.filterByArea = True
        params.minArea = max(min_area_px, expected_area * 0.4)
        params.maxArea = min(max_area_px, expected_area * 2.5)
    else:
        params.filterByArea = True
        params.minArea = min_area_px
        params.maxArea = max_area_px

    # A circular reference dot should score high on both circularity and
    # inertia ratio; this combination reliably rejects angular shapes (e.g.
    # the black modules of a nearby ArUco marker) that could otherwise be
    # mistaken for the reference point.
    params.filterByCircularity = True
    params.minCircularity = 0.85
    params.filterByInertia = True
    params.minInertiaRatio = 0.6
    params.filterByConvexity = True
    params.minConvexity = 0.9

    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(frame_gray)
    if not keypoints:
        return None

    if expected_diameter_px is not None:
        # Prefer the candidate closest to the expected size.
        best = min(keypoints, key=lambda kp: abs(kp.size - expected_diameter_px))
    else:
        # No size hint available — matches the "single unambiguous
        # reference point" assumption from Section 6.5, falling back to
        # the largest candidate.
        best = max(keypoints, key=lambda kp: kp.size)
    return (best.pt[0], best.pt[1])


class CoordinateMapper:
    """
    Stateful coordinate mapper: calibrate once at setup time (or once per
    session) against a frame containing both the ArUco marker and the
    reference BLOB, then repeatedly convert grasp points to world
    coordinates without re-detecting the marker on every frame.
    """

    def __init__(self, cfg: CameraConfig = DEFAULT_CONFIG.camera):
        self.cfg = cfg
        self.pixel_to_cm_ratio: Optional[float] = None
        self.reference_px: Optional[Tuple[float, float]] = None

    def calibrate(self, calibration_frame_gray: np.ndarray) -> bool:
        """
        Run once against a frame showing the ArUco marker and the reference
        BLOB together. Returns True on success. Because the camera is
        rigidly mounted, this only needs to be re-run if the camera is
        physically moved or the marker is relocated.
        """
        ratio = compute_pixel_to_cm_ratio(calibration_frame_gray, self.cfg)
        if ratio is None:
            return False
        expected_diameter_px = self.cfg.reference_blob_diameter_cm / ratio
        ref = detect_reference_blob(calibration_frame_gray, expected_diameter_px=expected_diameter_px)
        if ref is None:
            return False
        self.pixel_to_cm_ratio = ratio
        self.reference_px = ref
        return True

    def to_world(self, x_px: float, y_px: float) -> WorldPoint:
        """
        Convert a pixel coordinate to a world coordinate relative to the
        calibrated reference point. Raises if calibrate() has not been
        called successfully yet.
        """
        if self.pixel_to_cm_ratio is None or self.reference_px is None:
            raise RuntimeError("CoordinateMapper.calibrate() must succeed before to_world().")

        ref_x_px, ref_y_px = self.reference_px
        dx_px = x_px - ref_x_px
        dy_px = y_px - ref_y_px

        return WorldPoint(
            x_cm=dx_px * self.pixel_to_cm_ratio,
            y_cm=dy_px * self.pixel_to_cm_ratio,
            z_cm=self.cfg.camera_height_cm,
        )
