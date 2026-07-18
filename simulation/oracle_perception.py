"""
"Oracle" perception stand-ins: ground-truth implementations of the
classification, depth-estimation, and pose-estimation stages that read
directly from the simulator's SimWorld state instead of running inference.

These exist for exactly one purpose: validating that the simulator
(simulation/world.py, renderer.py, sim_robot.py) and the pipeline
orchestration (pipeline/sorter_pipeline.py) work correctly end-to-end,
without requiring the trained YOLO/MiDaS/Gen6D weights that
perception/classification.py, accessibility.py, and pose_estimation.py
depend on. They are deliberately simple "cheats" — a real deployment must
use the real perception modules.

The grasp-point stage is *not* fully mocked: for cardboard/paper (the
"edge" strategy), the oracle calls the real Canny-edge-detection code in
perception/grasp_point.py against the actual rendered frame, since that
code has no weight dependency and is worth exercising for real. Only the
"keypoint" strategy (bottle/can/jar) — which needs a fine-tuned YOLO
grasp-keypoint model — falls back to a ground-truth center point.

Usage:
    pipeline = SortingPipeline(
        robot=sim_robot,
        classifier=OracleClassifier(world),
        depth_estimator=OracleDepthEstimator(),
        pose_estimator=OraclePoseEstimator(),
        grasp_point_fn=oracle_grasp_point_fn,
    )
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from config.settings import GRASP_STRATEGY
from perception.classification import Detection
from perception.grasp_point import GraspPoint, select_edge_grasp_point
from simulation.objects import appearance_for
from simulation.renderer import world_to_px
from simulation.world import SimWorld


class OracleClassifier:
    """Ground-truth "classifier": reads object positions directly from the
    SimWorld instead of running YOLO, and constructs bounding boxes from
    each object's known class-specific footprint (simulation/objects.py)."""

    def __init__(self, world: SimWorld):
        self.world = world

    def detect(self, frame: np.ndarray) -> List[Detection]:
        detections = []
        for obj in self.world.sink_objects:
            appearance = appearance_for(obj.material)
            if appearance.shape == "circle":
                half_w = half_h = appearance.size_cm[0]
            else:
                half_w = appearance.size_cm[0] / 2.0
                half_h = appearance.size_cm[1] / 2.0
            # Use the axis-aligned bound of the (possibly rotated)
            # footprint, padded slightly, matching the loose-but-correct
            # boxes a real detector would produce.
            pad = 1.3
            cx_px, cy_px = world_to_px(obj.x_cm, obj.y_cm)
            from simulation.renderer import CM_PER_PX
            hw_px = (half_w * pad) / CM_PER_PX
            hh_px = (half_h * pad) / CM_PER_PX
            bbox = (cx_px - hw_px, cy_px - hh_px, cx_px + hw_px, cy_px + hh_px)
            detections.append(Detection(material=obj.material, confidence=1.0, bbox=bbox))
        return detections


class OracleDepthEstimator:
    """
    Ground-truth "depth estimator": since the oracle classifier already
    produces exact bounding boxes, perception/accessibility.py's real
    occlusion-penalty logic (computed from bounding-box IoU) already
    provides a meaningful accessibility signal on its own. Returning a
    uniform (zero) depth map means ranking falls back entirely to that
    occlusion penalty, which is a reasonable stand-in absent a true
    "height in the pile" signal in this 2D simulation.
    """

    def estimate(self, frame_rgb: np.ndarray) -> np.ndarray:
        return np.zeros(frame_rgb.shape[:2], dtype=np.float32)


class OraclePoseEstimator:
    """Ground-truth "pose estimator" stub. Returns None (no pose available)
    for every object, matching the already-supported code path where the
    pipeline falls back to an unconstrained grasp orientation — mirroring
    a deployment that hasn't yet captured Gen6D reference images."""

    def estimate(self, frame: np.ndarray, roi: Detection):
        return None


def oracle_grasp_point_fn(
    frame: np.ndarray,
    roi: Detection,
    depth_map: Optional[np.ndarray] = None,
) -> Optional[GraspPoint]:
    """
    Ground-truth-assisted grasp-point estimation:
      - "edge" strategy (cardboard, paper): delegates to the REAL
        Canny-edge-detection implementation in perception/grasp_point.py,
        run against the actual rendered frame — no cheating here, this
        code path has no trained-weight dependency and is fully exercised.
      - "keypoint" strategy (bottle, can, jar): returns the object's known
        bounding-box center as a stand-in for the fine-tuned YOLO
        grasp-keypoint model, which is not available without weights.
    """
    strategy = GRASP_STRATEGY[roi.material]
    if strategy == "edge":
        import cv2
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return select_edge_grasp_point(gray, roi, depth_map)

    cx, cy = roi.center_px
    return GraspPoint(x_px=cx, y_px=cy, confidence=1.0, strategy="keypoint")
