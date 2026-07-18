"""
Top-level orchestration of the full sorting pipeline, implementing the
loop shown in Figure 2 of the report:

    classify -> rank by accessibility -> grasp-point estimation ->
    6D pose estimation -> pixel-to-world mapping -> motion planning ->
    bin placement -> repeat until the mixed bin is empty.

This module wires the perception, planning, and placement stages together
into a single `SortingCycleResult` per iteration. It does not talk to
physical hardware directly — a `RobotInterface` protocol is defined below
so that this pipeline can be driven by either a real robot driver or a
simulated one (see simulation/sim_robot.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

from config.settings import DEFAULT_CONFIG, MaterialClass, MAX_GRIP_FORCE_N
from perception.classification import RecyclableClassifier, Detection
from perception.accessibility import DepthEstimator, rank_objects, RankedDetection
from perception.grasp_point import estimate_grasp_point, GraspPoint
from perception.pose_estimation import PoseEstimator, Pose6D, grasp_orientation_from_pose
from perception.coordinate_mapping import CoordinateMapper, WorldPoint
from planning.motion_planner import MotionPlanner, MotionPlan, SolutionSource
from planning.ik_neural_net import NeuralIKModel
from placement.bin_placement import BinPlacementManager, BinSlot


@dataclass
class SortingCycleResult:
    """Everything that happened during one classify-pick-place cycle."""
    detection: Optional[Detection]
    grasp_point: Optional[GraspPoint]
    pose: Optional[Pose6D]
    world_point: Optional[WorldPoint]
    motion_plan: Optional[MotionPlan]
    target_slot: Optional[BinSlot]
    success: bool
    failure_reason: Optional[str] = None
    place_motion_plan: Optional[MotionPlan] = None


class RobotInterface(Protocol):
    """Minimal interface a physical or simulated robot driver must expose."""

    def capture_frame(self) -> np.ndarray:
        """Return the current BGR frame from the overhead camera."""
        ...

    def move_to_joint_angles(self, theta1: float, theta2: float, theta3: float) -> None:
        ...

    def close_gripper(self, max_force_n: float) -> bool:
        """
        Close the gripper and return whether an object was actually
        grasped (e.g. via a finger-gap or force sensor on physical
        hardware; via proximity-to-object in simulation/sim_robot.py).
        The pipeline treats a False return as a failed pick — a real or
        simulated arm can execute a perfectly valid motion plan and still
        close on empty space if the upstream perception/IK stages had
        enough accumulated error to miss the object.
        """
        ...

    def open_gripper(self) -> None:
        ...


class SortingPipeline:
    def __init__(
        self,
        robot: RobotInterface,
        nn_ik_model: Optional[NeuralIKModel] = None,
        config=DEFAULT_CONFIG,
        classifier=None,
        depth_estimator=None,
        pose_estimator=None,
        grasp_point_fn=None,
    ):
        """
        `classifier`, `depth_estimator`, `pose_estimator`, and
        `grasp_point_fn` default to the real, trained-weight-dependent
        implementations (RecyclableClassifier, DepthEstimator,
        PoseEstimator, perception.grasp_point.estimate_grasp_point) and
        normally shouldn't be overridden.

        They exist as constructor parameters — rather than requiring
        callers to monkeypatch module internals — specifically so the
        pipeline can be exercised end-to-end without trained weights, e.g.
        against simulation/oracle_perception.py's ground-truth stand-ins
        when running in simulation/run_simulation.py with `--oracle`. Swap
        these back to the defaults (by simply not passing them) once real
        weights are available; nothing else about the pipeline changes.
        """
        self.robot = robot
        self.cfg = config

        self.classifier = classifier or RecyclableClassifier(config.detection)
        self.depth_estimator = depth_estimator or DepthEstimator(config.depth)
        self.pose_estimator = pose_estimator or PoseEstimator(config.pose)
        self.grasp_point_fn = grasp_point_fn or estimate_grasp_point
        self.coordinate_mapper = CoordinateMapper(config.camera)
        self.motion_planner = MotionPlanner(nn_ik_model, config.arm)
        self.bin_manager = BinPlacementManager()

        self._calibrated = False

    def calibrate(self, calibration_frame_bgr: np.ndarray) -> bool:
        gray = _to_gray(calibration_frame_bgr)
        self._calibrated = self.coordinate_mapper.calibrate(gray)
        return self._calibrated

    def run_one_cycle(self) -> SortingCycleResult:
        """
        Execute a single classify -> pick -> place cycle and return a
        structured result describing what happened, for logging/testing.
        Does not loop; callers are expected to call this repeatedly until
        no detections remain (mirroring the "repeat until bin is empty"
        loop in Figure 2).

        If a candidate object's grasp point can't be found, is unreachable,
        or the physical grasp attempt fails (gripper closes on empty
        space), the next-ranked candidate is tried within the same cycle
        before giving up — matching the "if the grasping spot cannot be
        spotted, the robot hand tries to pick up the second registered
        highest object" fallback described in Section 6.3.2.1 of the
        report, extended here to also cover a failed physical grasp, not
        just a failure to find a grasp point in the first place.
        """
        if not self._calibrated:
            return SortingCycleResult(
                None, None, None, None, None, None, False,
                failure_reason="Pipeline not calibrated — call calibrate() first.",
            )

        frame = self.robot.capture_frame()

        # Stage 1 — classification
        detections = self.classifier.detect(frame)
        if not detections:
            return SortingCycleResult(None, None, None, None, None, None, False,
                                       failure_reason="No objects detected — bin may be empty.")

        # Stage 2 — accessibility ranking
        depth_map = self.depth_estimator.estimate(frame)
        ranked = rank_objects(detections, depth_map, self.cfg.depth)

        last_failure = SortingCycleResult(
            None, None, None, None, None, None, False,
            failure_reason="No graspable point found for any detected object.",
        )

        for candidate in ranked:
            attempt = self._attempt_pick_and_place(frame, candidate.detection, depth_map)
            if attempt.success:
                return attempt
            last_failure = attempt

        return last_failure

    def _attempt_pick_and_place(
        self, frame: np.ndarray, detection: Detection, depth_map: np.ndarray,
    ) -> SortingCycleResult:
        """Run stages 3-7 plus robot execution for a single candidate
        object. Returns a SortingCycleResult; success=False on any failure,
        with the reserved bin slot (if any) released before returning."""

        # Stage 3 — grasp-point estimation
        grasp = self.grasp_point_fn(frame, detection, depth_map)
        if grasp is None:
            return SortingCycleResult(None, None, None, None, None, None, False,
                                       failure_reason=f"No graspable point found for {detection.material.value}.")

        # Stage 4 — 6D pose estimation (used only to derive an approach angle)
        pose = self.pose_estimator.estimate(frame, detection)
        orientation = grasp_orientation_from_pose(pose, detection.material) if pose else None

        # Stage 5 — pixel-to-world coordinate mapping
        world_point = self.coordinate_mapper.to_world(grasp.x_px, grasp.y_px)

        # Stage 6 — motion planning
        plan = self.motion_planner.plan(world_point.x_cm, world_point.y_cm, orientation)
        if plan.joints is None:
            return SortingCycleResult(
                detection, grasp, pose, world_point, plan, None, False,
                failure_reason=f"Target unreachable (source={plan.source.value}).",
            )

        # Stage 7 — bin placement slot assignment
        slot = self.bin_manager.next_slot(detection.material)
        if slot is None:
            return SortingCycleResult(
                detection, grasp, pose, world_point, plan, None, False,
                failure_reason=f"Bin for {detection.material.value} is full.",
            )

        # Plan the transit from the grasp point to the assigned bin slot
        # before executing anything on the robot, so a failure here doesn't
        # leave the gripper closed around an object with nowhere to go.
        place_plan = self.motion_planner.plan(slot.position_cm[0], slot.position_cm[1], None)
        if place_plan.joints is None:
            slot.occupied = False
            return SortingCycleResult(
                detection, grasp, pose, world_point, plan, None, False,
                failure_reason=f"Could not plan a path to the {slot.bin_name} bin (source={place_plan.source.value}).",
                place_motion_plan=place_plan,
            )

        # Execute on the robot (or simulator): move to the grasp point and
        # attempt to grip the object.
        self.robot.move_to_joint_angles(plan.joints.theta1, plan.joints.theta2, plan.joints.theta3)
        grasped = self.robot.close_gripper(MAX_GRIP_FORCE_N[detection.material])
        if not grasped:
            # The motion plan and slot assignment were both valid, but the
            # gripper closed on empty space — e.g. accumulated pixel/world
            # and IK error placed the end-effector just outside the
            # object's true extent. Reset the gripper and release the
            # reserved slot; the caller will try the next-ranked candidate.
            self.robot.open_gripper()
            slot.occupied = False
            return SortingCycleResult(
                detection, grasp, pose, world_point, plan, None, False,
                failure_reason=f"Grasp failed for {detection.material.value} — gripper closed but no object was detected.",
                place_motion_plan=place_plan,
            )

        # Transit to the assigned bin slot and release.
        self.robot.move_to_joint_angles(place_plan.joints.theta1, place_plan.joints.theta2, place_plan.joints.theta3)
        self.robot.open_gripper()

        return SortingCycleResult(
            detection=detection,
            grasp_point=grasp,
            pose=pose,
            world_point=world_point,
            motion_plan=plan,
            target_slot=slot,
            success=True,
            place_motion_plan=place_plan,
        )

    def run_until_empty(self, max_cycles: int = 100) -> list:
        """
        Repeatedly run cycles until no objects are detected (the bin is
        empty) or `max_cycles` is reached, whichever comes first.

        Per-object failures — a missed grasp, an unreachable target, or a
        full bin for one particular material — do not stop the run; they
        are recoverable in the sense that other objects may still be
        sortable, so the loop simply continues to the next cycle. Only
        "no objects detected" (the bin is actually empty) stops the loop
        early; `max_cycles` remains as a hard safety cap against looping
        forever if the same object keeps failing to be picked.
        """
        results = []
        for _ in range(max_cycles):
            result = self.run_one_cycle()
            results.append(result)
            if not result.success and result.detection is None and result.motion_plan is None:
                # Only "no objects detected" / "not calibrated" produce a
                # result with no detection and no motion plan at all —
                # every per-object failure path always sets `detection`.
                break
        return results


def _to_gray(frame_bgr: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
