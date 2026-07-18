"""
World state for the simulation: the set of recyclable objects still sitting
in the mixed bin, the set already placed into sorted bins, the "sink"
region's world-frame bounds, and the arm's current joint angles / gripper
state. This is deliberately a plain data container — the actual pick/place
physics live in simulation/sim_robot.py, and rendering lives in
simulation/renderer.py (the flat top-down camera view used by the real
perception stack) and simulation/renderer_3d.py (a 3D visualization used
only for human-facing GIF export, not by the pipeline itself).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from config.settings import MaterialClass
from planning.kinematics import JointAngles
from simulation.objects import SimObject


@dataclass
class SinkRegion:
    """Axis-aligned world-frame rectangle objects are randomly placed
    within. These bounds were empirically validated (see
    simulation/scenario_generator.py module notes and the project's
    development notes) against the hybrid NN+numerical IK solver in
    planning/motion_planner.py to converge reliably (100% of 40 random
    sample points converged to <0.15 cm error) — the arm's reachable
    workspace is not simply "anything within its max-reach radius" once
    joint limits are accounted for, so this region was chosen by scanning
    candidates rather than picked arbitrarily. It also does not overlap any
    bin (see placement/bin_placement.py DEFAULT_BIN_LAYOUTS, all of which
    have x >= 15)."""
    x_min_cm: float = -34.0
    x_max_cm: float = -6.0
    y_min_cm: float = 22.0
    y_max_cm: float = 44.0

    @property
    def center(self) -> Tuple[float, float]:
        return (
            (self.x_min_cm + self.x_max_cm) / 2.0,
            (self.y_min_cm + self.y_max_cm) / 2.0,
        )


@dataclass
class WorldSnapshot:
    """
    An immutable copy of SimWorld's state at one instant. SimulatedRobot
    records one of these on every action (see simulation/sim_robot.py)
    so that a GIF can be rendered afterward — including in 3D — without
    the later-mutated live SimWorld/SimObject instances corrupting
    earlier frames (SimObject.x_cm/y_cm are updated in place as objects
    are picked and placed, so rendering directly from live references
    after the fact would show every frame in its final state).
    """
    joints: JointAngles
    gripper_closed: bool
    held_object: Optional[SimObject]
    sink_objects: List[SimObject]
    placed_objects: List[SimObject]


@dataclass
class SimWorld:
    sink: SinkRegion = field(default_factory=SinkRegion)
    sink_objects: List[SimObject] = field(default_factory=list)
    placed_objects: List[SimObject] = field(default_factory=list)

    # Arm/gripper state, updated by SimulatedRobot.
    joints: JointAngles = field(default_factory=lambda: JointAngles(1.6, -0.6, -0.4))
    gripper_closed: bool = False
    held_object: Optional[SimObject] = None

    def add_object(self, obj: SimObject) -> None:
        self.sink_objects.append(obj)

    def is_empty(self) -> bool:
        return len(self.sink_objects) == 0 and self.held_object is None

    def find_nearest_sink_object(
        self, x_cm: float, y_cm: float, max_radius_cm: Optional[float] = None
    ) -> Optional[SimObject]:
        """
        Return the sink object whose center is nearest (x_cm, y_cm), or
        None if the sink is empty or the nearest object's own
        material-specific grasp radius is exceeded (when max_radius_cm is
        not overridden by the caller).
        """
        from simulation.objects import appearance_for

        best = None
        best_dist = float("inf")
        for obj in self.sink_objects:
            dist = ((obj.x_cm - x_cm) ** 2 + (obj.y_cm - y_cm) ** 2) ** 0.5
            radius = max_radius_cm if max_radius_cm is not None else appearance_for(obj.material).grasp_radius_cm
            if dist <= radius and dist < best_dist:
                best = obj
                best_dist = dist
        return best

    def counts_by_material(self) -> dict:
        counts = {m: 0 for m in MaterialClass}
        for obj in self.sink_objects:
            counts[obj.material] += 1
        return counts

    def snapshot(self) -> WorldSnapshot:
        """Take an immutable copy of the current state for later
        (possibly out-of-order) rendering — see WorldSnapshot docstring."""
        return WorldSnapshot(
            joints=JointAngles(self.joints.theta1, self.joints.theta2, self.joints.theta3),
            gripper_closed=self.gripper_closed,
            held_object=copy.copy(self.held_object) if self.held_object is not None else None,
            sink_objects=[copy.copy(o) for o in self.sink_objects],
            placed_objects=[copy.copy(o) for o in self.placed_objects],
        )
