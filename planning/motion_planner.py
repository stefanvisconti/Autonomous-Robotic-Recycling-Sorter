"""
Stage 6 — Grasping & motion planning.

Implements the hybrid inverse-kinematics hierarchy described in Section
5.7 of the report:

    1. Try the numerical solver (Levenberg-Marquardt) from the arm's
       resting position.
    2. If it fails to converge, get an initial guess from the neural-network
       IK model and retry the numerical solver from that starting point.
    3. If it still fails to converge, fall back to the neural network's
       raw output directly (clamped to joint limits), accepting a less
       precise but non-empty result rather than leaving the arm idle.

This mirrors the flowchart in the original dish-sorting report (their
Figure 54), adapted here to also carry the target grasp orientation
(from perception/pose_estimation.py) through to the IK solver so the
gripper approaches bottles and cardboard edges at the correct angle.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from config.settings import ArmConfig, DEFAULT_CONFIG
from planning.kinematics import JointAngles, is_within_joint_limits
from planning.ik_numerical import solve_ik_numerical
from planning.ik_neural_net import NeuralIKModel


class SolutionSource(str, Enum):
    NUMERICAL_NAIVE_GUESS = "numerical_naive_guess"
    NUMERICAL_NN_GUESS = "numerical_nn_guess"
    NEURAL_NETWORK_FALLBACK = "neural_network_fallback"
    UNREACHABLE = "unreachable"


@dataclass
class MotionPlan:
    joints: Optional[JointAngles]
    source: SolutionSource
    residual_norm_cm: float


class MotionPlanner:
    def __init__(
        self,
        nn_model: Optional[NeuralIKModel] = None,
        arm: ArmConfig = DEFAULT_CONFIG.arm,
    ):
        self.nn_model = nn_model
        self.arm = arm

    def plan(
        self,
        target_x_cm: float,
        target_y_cm: float,
        target_orientation_rad: Optional[float] = None,
    ) -> MotionPlan:
        # Step 1: numerical solver from the naive (resting-position) guess.
        result = solve_ik_numerical(
            target_xy=(target_x_cm, target_y_cm),
            initial_guess=None,
            target_orientation=target_orientation_rad,
            arm=self.arm,
        )
        if result.converged:
            return MotionPlan(
                joints=result.joints,
                source=SolutionSource.NUMERICAL_NAIVE_GUESS,
                residual_norm_cm=result.residual_norm,
            )

        # Step 2: retry with a neural-network-generated initial guess, if
        # a trained model is available.
        if self.nn_model is not None:
            nn_guess = self.nn_model.predict(
                target_x_cm, target_y_cm, target_orientation_rad or 0.0
            )
            result = solve_ik_numerical(
                target_xy=(target_x_cm, target_y_cm),
                initial_guess=nn_guess,
                target_orientation=target_orientation_rad,
                arm=self.arm,
            )
            if result.converged:
                return MotionPlan(
                    joints=result.joints,
                    source=SolutionSource.NUMERICAL_NN_GUESS,
                    residual_norm_cm=result.residual_norm,
                )

            # Step 3: fall back to the raw neural-network output directly,
            # clamped into joint limits (the NN is a regressor and can
            # slightly overshoot the trained range near the workspace edge).
            clamped = JointAngles.from_array(
                np.clip(
                    nn_guess.as_array(),
                    [b[0] for b in self.arm.joint_limits],
                    [b[1] for b in self.arm.joint_limits],
                )
            )
            if is_within_joint_limits(clamped, self.arm):
                return MotionPlan(
                    joints=clamped,
                    source=SolutionSource.NEURAL_NETWORK_FALLBACK,
                    residual_norm_cm=result.residual_norm,
                )

        # No solution found within joint limits by any method.
        return MotionPlan(
            joints=None,
            source=SolutionSource.UNREACHABLE,
            residual_norm_cm=float("inf"),
        )
