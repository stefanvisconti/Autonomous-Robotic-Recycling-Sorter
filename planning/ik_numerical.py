"""
Numerical inverse-kinematics solver, following Section 5.7 / 6.6.2 of the
report: given a target end-effector position (and optionally a target
orientation), find joint angles (t1, t2, t3) using the Levenberg-Marquardt
algorithm, with support for supplying an initial guess (e.g. from the
neural-network IK model in ik_neural_net.py) to improve convergence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import least_squares

from config.settings import ArmConfig, DEFAULT_CONFIG
from planning.kinematics import JointAngles, forward_kinematics, end_effector_orientation, is_within_joint_limits


@dataclass
class IKResult:
    joints: Optional[JointAngles]
    converged: bool
    residual_norm: float


def _residuals(
    theta: np.ndarray,
    target_xy: tuple,
    arm: ArmConfig,
    target_orientation: Optional[float],
    orientation_weight: float,
) -> np.ndarray:
    joints = JointAngles.from_array(theta)
    x, y = forward_kinematics(joints, arm)
    res = [x - target_xy[0], y - target_xy[1]]
    if target_orientation is not None:
        # Wrap the orientation error into [-pi, pi] before weighting so the
        # optimizer doesn't get pulled toward a spurious 2*pi-offset solution.
        orientation_error = end_effector_orientation(joints) - target_orientation
        orientation_error = (orientation_error + np.pi) % (2 * np.pi) - np.pi
        res.append(orientation_weight * orientation_error)
    return np.array(res)


def solve_ik_numerical(
    target_xy: tuple,
    initial_guess: Optional[JointAngles] = None,
    target_orientation: Optional[float] = None,
    orientation_weight: float = 1.0,
    arm: ArmConfig = DEFAULT_CONFIG.arm,
    max_nfev: int = 200,
) -> IKResult:
    """
    Solve for joint angles that place the end-effector at `target_xy`
    (and, optionally, at `target_orientation`) using Levenberg-Marquardt.

    If `initial_guess` is None, the arm's resting position (all joints at
    the midpoint of their limits) is used as a naive starting point — this
    mirrors the "Initial Position 1" case from the original report's
    numerical-optimization experiments, and is the case most likely to
    converge to a local minimum for targets far from that starting pose.
    """
    if initial_guess is None:
        # A generic "elbow-bent" starting pose, offset 30% of the way across
        # each joint's range from its lower limit. Empirically, starting
        # from the fully-extended pose (all angles at their range midpoint
        # or at zero) frequently locks the trust-region solver at a
        # boundary or a Jacobian singularity for this arm geometry — see
        # Section 6.6.2 of the report for a discussion of this local-minima
        # failure mode and why the neural-network-guess fallback exists.
        bounds_lo = np.array([b[0] for b in arm.joint_limits])
        bounds_hi = np.array([b[1] for b in arm.joint_limits])
        x0 = bounds_lo + 0.3 * (bounds_hi - bounds_lo)
    else:
        x0 = initial_guess.as_array()

    bounds_lo = np.array([b[0] for b in arm.joint_limits])
    bounds_hi = np.array([b[1] for b in arm.joint_limits])
    # Clip in case the supplied initial guess (e.g. from the neural-network
    # IK model) slightly overshoots a joint limit due to regression error —
    # scipy's bounded solver raises rather than clipping automatically.
    x0 = np.clip(x0, bounds_lo, bounds_hi)

    result = least_squares(
        _residuals,
        x0,
        args=(target_xy, arm, target_orientation, orientation_weight),
        method="trf",  # trust-region reflective supports bounds; used as the
                        # bounded stand-in for unconstrained Levenberg-Marquardt
        bounds=(bounds_lo, bounds_hi),
        max_nfev=max_nfev,
    )

    joints = JointAngles.from_array(result.x)
    residual_norm = float(np.linalg.norm(result.fun[:2]))  # position error only
    converged = bool(result.success) and residual_norm < 0.5  # within 0.5 cm
    return IKResult(
        joints=joints if converged else None,
        converged=converged,
        residual_norm=residual_norm,
    )
