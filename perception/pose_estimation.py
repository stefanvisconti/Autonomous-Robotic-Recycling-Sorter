"""
Stage 4 — 6D pose estimation.

Wraps a Gen6D-style model-free 6-DoF pose estimator (detector -> viewpoint
selector -> volumetric pose refiner, see Section 5.5 of the report). Gen6D
was chosen over template-matching or CAD-model-based estimators because it
only requires a handful of posed RGB reference images per object class,
which is practical for recyclables whose printed labels and textures vary
far more between individual instances than dishware does.

This module defines the stable interface (`PoseEstimator.estimate`) used by
the rest of the pipeline. The actual Gen6D forward pass is delegated to the
upstream Gen6D repository/checkpoint; see README.md for setup instructions.

Requires: torch, and the Gen6D package (see project README for install steps)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from config.settings import PoseConfig, MaterialClass, DEFAULT_CONFIG
from perception.classification import Detection


@dataclass
class Pose6D:
    """
    A 6-DoF object pose: 3x3 rotation matrix + 3D translation vector, in the
    camera coordinate frame. Translation units are centimeters, consistent
    with the rest of the pipeline's coordinate conventions.
    """
    rotation: np.ndarray     # 3x3
    translation: np.ndarray  # (3,)
    confidence: float

    def as_quaternion(self) -> np.ndarray:
        """Convert the rotation matrix to a unit quaternion (w, x, y, z)."""
        r = self.rotation
        trace = np.trace(r)
        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (r[2, 1] - r[1, 2]) * s
            y = (r[0, 2] - r[2, 0]) * s
            z = (r[1, 0] - r[0, 1]) * s
        else:
            # Standard fallback branches for numerically stable extraction
            # when the trace is small; see Shepperd's method.
            i = np.argmax([r[0, 0], r[1, 1], r[2, 2]])
            if i == 0:
                s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
                w = (r[2, 1] - r[1, 2]) / s
                x = 0.25 * s
                y = (r[0, 1] + r[1, 0]) / s
                z = (r[0, 2] + r[2, 0]) / s
            elif i == 1:
                s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
                w = (r[0, 2] - r[2, 0]) / s
                x = (r[0, 1] + r[1, 0]) / s
                y = 0.25 * s
                z = (r[1, 2] + r[2, 1]) / s
            else:
                s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
                w = (r[1, 0] - r[0, 1]) / s
                x = (r[0, 2] + r[2, 0]) / s
                y = (r[1, 2] + r[2, 1]) / s
                z = 0.25 * s
        return np.array([w, x, y, z])


class PoseEstimator:
    """
    Gen6D-style pose estimator. One reference-image set is required per
    material class (or per object instance, for higher accuracy) ahead of
    deployment; see train/build_pose_references.py for a helper script that
    captures and organizes these reference sets.
    """

    def __init__(self, cfg: PoseConfig = DEFAULT_CONFIG.pose, reference_dir: str = "pose_refs/"):
        self.cfg = cfg
        self.reference_dir = reference_dir
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return
        try:
            # The Gen6D reference implementation is not a pip package at the
            # time of writing; it is vendored under third_party/gen6d/ per
            # the setup instructions in README.md.
            from third_party.gen6d.estimator import Gen6DEstimator
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Gen6D could not be imported. Follow the vendoring "
                "instructions in README.md before calling PoseEstimator.estimate()."
            ) from exc
        self._model = Gen6DEstimator(
            reference_dir=self.reference_dir,
            num_reference_views=self.cfg.num_reference_views,
            refine_iterations=self.cfg.refine_iterations,
        )

    def estimate(
        self,
        frame: np.ndarray,
        roi: Detection,
    ) -> Optional[Pose6D]:
        """
        Estimate the 6D pose of the object inside `roi`'s bounding box.

        Internally this runs the three Gen6D stages described in Section
        5.5: (1) detect the object within the crop by matching against the
        class's reference image set, (2) select the reference viewpoint
        that best matches the query crop to produce an initial pose, and
        (3) refine that pose with the volumetric pose refiner.
        """
        self._load_model()
        x_min, y_min, x_max, y_max = [int(round(v)) for v in roi.bbox]
        crop = frame[max(y_min, 0):y_max, max(x_min, 0):x_max]
        if crop.size == 0:
            return None

        result = self._model.predict(crop, object_class=roi.material.value)
        if result is None:
            return None

        return Pose6D(
            rotation=np.asarray(result.rotation, dtype=np.float64),
            translation=np.asarray(result.translation, dtype=np.float64),
            confidence=float(result.confidence),
        )


def grasp_orientation_from_pose(pose: Pose6D, material: MaterialClass) -> float:
    """
    Reduce a full 6D pose down to a single gripper approach angle (radians,
    about the camera's optical axis), which is all the two-finger gripper
    described in Section 2.4 needs to align itself with an elongated object
    such as a bottle or a folded piece of cardboard.

    The object's local x-axis (first column of the rotation matrix) is
    projected onto the image plane and its angle is returned.
    """
    local_x_axis = pose.rotation[:, 0]
    angle = float(np.arctan2(local_x_axis[1], local_x_axis[0]))
    return angle
