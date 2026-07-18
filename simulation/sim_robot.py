"""
SimulatedRobot: a drop-in implementation of pipeline.sorter_pipeline's
RobotInterface protocol, backed by simulation/world.py + renderer.py
instead of physical hardware.

Because it implements exactly the same four-method interface a physical
robot driver would, the *entire* rest of the pipeline — classification,
accessibility ranking, grasp-point estimation, pose estimation, coordinate
mapping, and motion planning — runs completely unmodified against it. Once
real trained weights (YOLO, MiDaS, Gen6D) are available, swapping this
simulated robot for a physical one is the only change needed.

Pick/place physics are intentionally simple (no collision detection, no
gripper-force simulation, no dynamics): closing the gripper attaches the
nearest sink object within that object's class-specific grasp radius
(config: simulation/objects.py MATERIAL_APPEARANCE) to the end-effector;
opening the gripper releases whatever is currently held at the
end-effector's current position. This is enough to exercise the full
perception -> planning -> placement loop end-to-end, including the
transit-to-bin-slot motion added in pipeline/sorter_pipeline.py.

Two independent recordings are kept when record_frames=True:
  - self.frames: the flat top-down camera frames (simulation/renderer.py) —
    exactly what the pipeline's perception stack actually sees.
  - self.snapshots: lightweight WorldSnapshot copies of the full state —
    used by save_gif() to render an angled 3D animation
    (simulation/renderer_3d.py) purely for human-facing visualization.
    Nothing about the pipeline's perception depends on this.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from config.settings import ArmConfig, CameraConfig, DEFAULT_CONFIG
from planning.kinematics import JointAngles, forward_kinematics
from simulation.objects import SimObject
from simulation.renderer import render_frame
from simulation.world import SimWorld, WorldSnapshot


@dataclass
class SimEvent:
    """A single logged robot action, for debugging/animation/analysis."""
    kind: str  # "move" | "close" | "open"
    joints: Tuple[float, float, float]
    detail: Optional[str] = None


class SimulatedRobot:
    def __init__(
        self,
        world: SimWorld,
        arm_cfg: ArmConfig = DEFAULT_CONFIG.arm,
        camera_cfg: CameraConfig = DEFAULT_CONFIG.camera,
        record_frames: bool = False,
    ):
        self.world = world
        self.arm_cfg = arm_cfg
        self.camera_cfg = camera_cfg
        self.record_frames = record_frames
        self.history: List[SimEvent] = []
        self.frames: List[np.ndarray] = []
        self.snapshots: List[WorldSnapshot] = []

        if self.record_frames:
            self._record()

    # ---- RobotInterface protocol -----------------------------------

    def capture_frame(self) -> np.ndarray:
        return render_frame(self.world, self.camera_cfg, self.arm_cfg)

    def move_to_joint_angles(self, theta1: float, theta2: float, theta3: float) -> None:
        self.world.joints = JointAngles(theta1, theta2, theta3)
        self.history.append(SimEvent("move", (theta1, theta2, theta3)))
        if self.record_frames:
            self._record()

    def close_gripper(self, max_force_n: float) -> bool:
        self.world.gripper_closed = True
        ee_x, ee_y = forward_kinematics(self.world.joints, self.arm_cfg)

        picked: Optional[SimObject] = self.world.find_nearest_sink_object(ee_x, ee_y)
        detail = None
        if picked is not None:
            picked.picked = True
            self.world.sink_objects.remove(picked)
            self.world.held_object = picked
            detail = f"picked {picked.material.value} (id={picked.id})"
        else:
            detail = "no object within grasp radius — closed on empty space"

        self.history.append(SimEvent("close", self._current_theta(), detail))
        if self.record_frames:
            self._record()

        return picked is not None

    def open_gripper(self) -> None:
        self.world.gripper_closed = False
        detail = None
        if self.world.held_object is not None:
            ee_x, ee_y = forward_kinematics(self.world.joints, self.arm_cfg)
            obj = self.world.held_object
            obj.x_cm, obj.y_cm = ee_x, ee_y
            self.world.placed_objects.append(obj)
            self.world.held_object = None
            detail = f"released {obj.material.value} (id={obj.id}) at ({ee_x:.1f}, {ee_y:.1f})"
        else:
            detail = "opened with nothing held"

        self.history.append(SimEvent("open", self._current_theta(), detail))
        if self.record_frames:
            self._record()

    # ---- Helpers ------------------------------------------------------

    def _current_theta(self) -> Tuple[float, float, float]:
        j = self.world.joints
        return (j.theta1, j.theta2, j.theta3)

    def _record(self) -> None:
        """Capture both the flat camera frame and a full-state snapshot
        for the current instant. Called after every action when
        record_frames=True."""
        self.frames.append(self.capture_frame())
        self.snapshots.append(self.world.snapshot())

    def save_frames(self, out_dir: str, prefix: str = "frame") -> List[str]:
        """Write every recorded flat top-down camera frame (requires
        record_frames=True) to `out_dir` as numbered PNGs, and return
        their paths. This is exactly what the pipeline's perception stack
        saw at each step — mainly useful for debugging perception issues.
        For a shareable summary of a run, prefer save_gif()."""
        import os
        import cv2

        os.makedirs(out_dir, exist_ok=True)
        paths = []
        for i, frame in enumerate(self.frames):
            path = os.path.join(out_dir, f"{prefix}_{i:04d}.png")
            cv2.imwrite(path, frame)
            paths.append(path)
        return paths

    def save_gif(
        self,
        path: str,
        frame_duration_ms: int = 400,
        hold_last_frame_ms: int = 1500,
        loop: int = 0,
        elev: float = 28,
        azim: float = -60,
    ) -> str:
        """
        Render every recorded WorldSnapshot (requires record_frames=True)
        from an angled 3D perspective (simulation/renderer_3d.py) and
        encode the result as a single animated GIF, returning the path
        written. This is purely a visualization — it has no bearing on
        what the pipeline's perception stack actually sees, which is
        always the flat top-down frame from simulation/renderer.py (see
        save_frames() to inspect those instead).

        Parameters
        ----------
        path : str
            Output file path, e.g. "out/sim_run.gif". Parent directories
            are created if needed.
        frame_duration_ms : int
            Display duration for each frame, in milliseconds.
        hold_last_frame_ms : int
            Extra display duration for the final frame, so the completed
            (or failed) end state is visible for a moment rather than
            immediately looping.
        loop : int
            Number of times the GIF should loop; 0 means loop forever,
            matching PIL's convention.
        elev, azim : float
            Camera elevation/azimuth angle (degrees) for the 3D view,
            passed through to simulation/renderer_3d.render_frame_3d.
        """
        import os
        from PIL import Image
        from simulation.renderer_3d import render_frame_3d

        if not self.snapshots:
            raise ValueError(
                "No frames recorded — construct SimulatedRobot with "
                "record_frames=True to use save_gif()."
            )

        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        pil_frames = [
            Image.fromarray(render_frame_3d(
                snapshot, arm_cfg=self.arm_cfg, sink=self.world.sink, elev=elev, azim=azim,
            ))
            for snapshot in self.snapshots
        ]
        durations = [frame_duration_ms] * len(pil_frames)
        durations[-1] += hold_last_frame_ms

        pil_frames[0].save(
            path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=durations,
            loop=loop,
            optimize=False,
        )
        return path
