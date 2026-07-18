"""
Forward kinematics for the three-link planar robotic arm described in
Section 2.4 of the report. Matches the derivation used for the original
dish-sorting arm:

    x_e = l1*cos(t1) + l2*cos(t1+t2) + l3*cos(t1+t2+t3)
    y_e = l1*sin(t1) + l2*sin(t1+t2) + l3*sin(t1+t2+t3)

where (x_e, y_e) is the end-effector position, (t1, t2, t3) are the joint
angles, and (l1, l2, l3) are the link lengths.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from config.settings import ArmConfig, DEFAULT_CONFIG


@dataclass
class JointAngles:
    theta1: float
    theta2: float
    theta3: float

    def as_array(self) -> np.ndarray:
        return np.array([self.theta1, self.theta2, self.theta3])

    @classmethod
    def from_array(cls, arr) -> "JointAngles":
        return cls(theta1=float(arr[0]), theta2=float(arr[1]), theta3=float(arr[2]))


def forward_kinematics(
    joints: JointAngles,
    arm: ArmConfig = DEFAULT_CONFIG.arm,
) -> Tuple[float, float]:
    """Compute the (x, y) end-effector position for a given set of joint angles."""
    l1, l2, l3 = arm.link_lengths_cm
    t1, t2, t3 = joints.theta1, joints.theta2, joints.theta3

    x = l1 * np.cos(t1) + l2 * np.cos(t1 + t2) + l3 * np.cos(t1 + t2 + t3)
    y = l1 * np.sin(t1) + l2 * np.sin(t1 + t2) + l3 * np.sin(t1 + t2 + t3)
    return float(x), float(y)


def end_effector_orientation(joints: JointAngles) -> float:
    """
    The end-effector's orientation relative to the base frame is simply the
    sum of joint angles for a planar serial-link arm (each link's angle is
    defined relative to the previous one).
    """
    return joints.theta1 + joints.theta2 + joints.theta3


def is_within_joint_limits(joints: JointAngles, arm: ArmConfig = DEFAULT_CONFIG.arm) -> bool:
    angles = joints.as_array()
    for angle, (lo, hi) in zip(angles, arm.joint_limits):
        if not (lo <= angle <= hi):
            return False
    return True


def max_reach_cm(arm: ArmConfig = DEFAULT_CONFIG.arm) -> float:
    """Sum of link lengths — the radius of the arm's maximum-reach circle."""
    return float(sum(arm.link_lengths_cm))


def random_reachable_pose(
    arm: ArmConfig = DEFAULT_CONFIG.arm,
    rng: np.random.Generator | None = None,
) -> JointAngles:
    """Sample a uniformly random set of joint angles within the arm's limits."""
    rng = rng or np.random.default_rng()
    angles = [rng.uniform(lo, hi) for lo, hi in arm.joint_limits]
    return JointAngles.from_array(angles)
