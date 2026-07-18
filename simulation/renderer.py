"""
Renders the simulated world into a synthetic overhead-camera BGR frame.

The rendered frame includes everything the real perception stack expects to
find in a real camera frame: an ArUco marker and a circular reference BLOB
(both detected by the *actual* perception/coordinate_mapping.py code, not a
simulator-only stand-in), the sink and bin regions, each recyclable object
drawn with a distinguishing shape/color, and an overlay of the arm's current
pose. Because calibration and coordinate mapping run the real detection
code against this rendered image, the round-trip (world -> pixels -> world)
is validated the same way it would be against a real camera.

Pixel <-> world convention (must match perception/coordinate_mapping.py's
CoordinateMapper.to_world exactly, since that is what the pipeline uses to
interpret pixels produced by this renderer):

    x_px = REFERENCE_PX[0] + x_cm / CM_PER_PX
    y_px = REFERENCE_PX[1] + y_cm / CM_PER_PX

i.e. no axis flip — increasing world y moves *down* the image. This is an
arbitrary but internally consistent convention; what matters is that the
renderer and CoordinateMapper agree, which is verified in
tests/test_simulation.py by round-tripping through the real ArUco/BLOB
detection code.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from config.settings import CameraConfig, DEFAULT_CONFIG
from planning.kinematics import JointAngles, forward_kinematics
from simulation.objects import SimObject, appearance_for
from simulation.world import SimWorld
from placement.bin_placement import BinLayout, DEFAULT_BIN_LAYOUTS

# Pixel <-> world calibration. Chosen so that the sink, all four bins, the
# arm's full-reach circle, and the ArUco marker (placed in an otherwise
# empty corner) all fit comfortably inside CANVAS_SIZE with margin.
CM_PER_PX = 0.15
REFERENCE_PX = (350, 60)      # pixel location of world (0, 0) — arm base & BLOB dot
CANVAS_SIZE = (700, 560)      # (width, height) in pixels
ARUCO_MARKER_WORLD_XY = (-45.0, 5.0)  # placed away from the sink/bins/arm sweep


def world_to_px(x_cm: float, y_cm: float) -> Tuple[int, int]:
    px = REFERENCE_PX[0] + x_cm / CM_PER_PX
    py = REFERENCE_PX[1] + y_cm / CM_PER_PX
    return int(round(px)), int(round(py))


def _draw_aruco_marker(canvas: np.ndarray, cfg: CameraConfig) -> None:
    aruco_dict_map = {
        "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
        "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
        "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
    }
    aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict_map[cfg.aruco_dictionary])
    marker_px = int(round(cfg.aruco_marker_length_cm / CM_PER_PX))
    marker_img = cv2.aruco.generateImageMarker(aruco_dict, 0, marker_px)

    x0, y0 = world_to_px(*ARUCO_MARKER_WORLD_XY)
    x1, y1 = x0 + marker_px, y0 + marker_px
    for c in range(3):
        canvas[y0:y1, x0:x1, c] = marker_img


def _draw_reference_blob(canvas: np.ndarray, camera_cfg: CameraConfig) -> None:
    radius_px = int(round((camera_cfg.reference_blob_diameter_cm / 2.0) / CM_PER_PX))
    cv2.circle(canvas, REFERENCE_PX, radius_px, color=(0, 0, 0), thickness=-1)


def _draw_region_outline(canvas: np.ndarray, x_min, y_min, x_max, y_max, color, label: str) -> None:
    p1 = world_to_px(x_min, y_min)
    p2 = world_to_px(x_max, y_max)
    cv2.rectangle(canvas, p1, p2, color=color, thickness=2)
    cv2.putText(canvas, label, (p1[0] + 3, p1[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


def _draw_bins(canvas: np.ndarray, layouts=DEFAULT_BIN_LAYOUTS) -> None:
    for name, layout in layouts.items():
        margin = layout.spacing_cm * 0.6
        x0 = layout.origin_cm[0] - margin
        y0 = layout.origin_cm[1] - margin
        x1 = layout.origin_cm[0] + (layout.cols - 1) * layout.spacing_cm + margin
        y1 = layout.origin_cm[1] + (layout.rows - 1) * layout.spacing_cm + margin
        _draw_region_outline(canvas, x0, y0, x1, y1, color=(120, 120, 120), label=name)


def _draw_object(canvas: np.ndarray, obj: SimObject) -> None:
    appearance = appearance_for(obj.material)
    cx, cy = world_to_px(obj.x_cm, obj.y_cm)

    if appearance.shape == "circle":
        radius_px = max(2, int(round(appearance.size_cm[0] / CM_PER_PX)))
        cv2.circle(canvas, (cx, cy), radius_px, appearance.color_bgr, thickness=-1)
        cv2.circle(canvas, (cx, cy), radius_px, (30, 30, 30), thickness=1)
    else:  # "rect"
        w_px = appearance.size_cm[0] / CM_PER_PX
        h_px = appearance.size_cm[1] / CM_PER_PX
        rect = ((cx, cy), (w_px, h_px), obj.rotation_deg)
        box = cv2.boxPoints(rect).astype(np.int32)
        cv2.fillConvexPoly(canvas, box, appearance.color_bgr)
        cv2.polylines(canvas, [box], isClosed=True, color=(30, 30, 30), thickness=1)


def _draw_arm(canvas: np.ndarray, joints: JointAngles, gripper_closed: bool, arm_cfg) -> None:
    l1, l2, l3 = arm_cfg.link_lengths_cm
    t1, t2, t3 = joints.theta1, joints.theta2, joints.theta3

    base_xy = (0.0, 0.0)
    j1_xy = (l1 * np.cos(t1), l1 * np.sin(t1))
    j2_xy = (
        j1_xy[0] + l2 * np.cos(t1 + t2),
        j1_xy[1] + l2 * np.sin(t1 + t2),
    )
    ee_xy = (
        j2_xy[0] + l3 * np.cos(t1 + t2 + t3),
        j2_xy[1] + l3 * np.sin(t1 + t2 + t3),
    )

    points_px = [world_to_px(*base_xy), world_to_px(*j1_xy), world_to_px(*j2_xy), world_to_px(*ee_xy)]
    for p, q in zip(points_px[:-1], points_px[1:]):
        cv2.line(canvas, p, q, color=(40, 40, 200), thickness=4, lineType=cv2.LINE_AA)
    for p in points_px[:-1]:
        cv2.circle(canvas, p, 5, (20, 20, 120), thickness=-1)

    gripper_color = (0, 0, 220) if gripper_closed else (0, 180, 0)
    cv2.circle(canvas, points_px[-1], 7, gripper_color, thickness=-1)


def render_frame(
    world: SimWorld,
    camera_cfg: CameraConfig = DEFAULT_CONFIG.camera,
    arm_cfg=DEFAULT_CONFIG.arm,
    canvas_size: Tuple[int, int] = CANVAS_SIZE,
) -> np.ndarray:
    """
    Render the current world state (sink objects, bins, arm pose) into a
    synthetic BGR camera frame, as a stand-in for `cv2.VideoCapture.read()`
    on physical hardware.
    """
    width, height = canvas_size
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    _draw_region_outline(
        canvas, world.sink.x_min_cm, world.sink.y_min_cm, world.sink.x_max_cm, world.sink.y_max_cm,
        color=(180, 130, 60), label="mixed bin",
    )
    _draw_bins(canvas)
    _draw_aruco_marker(canvas, camera_cfg)

    for obj in world.sink_objects:
        _draw_object(canvas, obj)

    for obj in world.placed_objects:
        _draw_object(canvas, obj)

    # An object currently held by the gripper is drawn at the end-effector
    # position rather than its (now stale) world position.
    if world.held_object is not None:
        l1, l2, l3 = arm_cfg.link_lengths_cm
        t1, t2, t3 = world.joints.theta1, world.joints.theta2, world.joints.theta3
        ee_x = l1 * np.cos(t1) + l2 * np.cos(t1 + t2) + l3 * np.cos(t1 + t2 + t3)
        ee_y = l1 * np.sin(t1) + l2 * np.sin(t1 + t2) + l3 * np.sin(t1 + t2 + t3)
        held_render = SimObject(
            material=world.held_object.material, x_cm=ee_x, y_cm=ee_y,
            rotation_deg=world.held_object.rotation_deg,
        )
        _draw_object(canvas, held_render)

    _draw_arm(canvas, world.joints, world.gripper_closed, arm_cfg)

    # Drawn last, on top of everything else: the arm's base coincides with
    # the world origin (config.settings.ArmConfig.base_position_cm =
    # (0, 0)), which is also where the reference BLOB must be pixel-exact
    # (see the module docstring) — if drawn earlier, the arm overlay could
    # partially occlude it and break BLOB detection.
    _draw_reference_blob(canvas, camera_cfg)

    return canvas
