"""
Simulated recyclable objects: their world-frame position/orientation and
the per-class physical/rendering properties (approximate footprint size,
draw color, grasp radius) used by simulation/renderer.py and
simulation/sim_robot.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count
from typing import Optional

from config.settings import MaterialClass

_id_counter = count(1)


@dataclass
class SimObject:
    """A single recyclable item placed in the simulated mixed bin."""
    material: MaterialClass
    x_cm: float
    y_cm: float
    rotation_deg: float = 0.0
    id: int = field(default_factory=lambda: next(_id_counter))
    picked: bool = False


@dataclass(frozen=True)
class MaterialAppearance:
    """
    Approximate physical footprint and rendering style for one material
    class. Sizes are in centimeters and are deliberately simple (circles
    and rectangles / boxes and cylinders in 3D) — enough to be visually
    distinguishable and to give Canny edge detection and BLOB/contour-based
    logic something realistic to work with, without requiring a full 3D
    asset pipeline.
    """
    color_bgr: tuple            # OpenCV uses BGR, not RGB
    shape: str                  # "circle" | "rect"
    size_cm: tuple              # (radius,) for circle, (width, height) for rect — top-down footprint
    grasp_radius_cm: float      # how close the gripper must be to pick it up
    height_cm: float = 3.0      # vertical extrusion used by the 3D visualizer (simulation/renderer_3d.py)


MATERIAL_APPEARANCE = {
    # grasp_radius_cm is sized to comfortably cover the object's
    # half-diagonal (the farthest an edge-detected grasp point can land
    # from the object's center) plus ~1.5 cm margin for small
    # pixel<->world round-trip error. Using a radius close to the
    # object's own half-*side* length is too tight: edge-strategy classes
    # (cardboard, paper) deliberately grasp a point on the object's edge,
    # not its center, so the pickup-detection radius must account for that.
    #
    # height_cm is a purely cosmetic 3D-visualizer value: bottles/cans are
    # drawn lying on their side (height ~= their footprint width, i.e.
    # diameter), the jar is drawn standing upright (taller than it is
    # wide), and cardboard/paper are drawn as thin flat sheets.
    MaterialClass.PLASTIC_BOTTLE: MaterialAppearance(
        color_bgr=(230, 180, 40), shape="rect", size_cm=(3.0, 9.0), grasp_radius_cm=6.5, height_cm=3.0,
    ),
    MaterialClass.ALUMINUM_CAN: MaterialAppearance(
        color_bgr=(200, 200, 200), shape="rect", size_cm=(3.2, 6.0), grasp_radius_cm=5.0, height_cm=3.2,
    ),
    MaterialClass.GLASS_JAR: MaterialAppearance(
        color_bgr=(180, 90, 180), shape="circle", size_cm=(3.5,), grasp_radius_cm=5.0, height_cm=7.0,
    ),
    MaterialClass.CARDBOARD: MaterialAppearance(
        color_bgr=(60, 120, 170), shape="rect", size_cm=(10.0, 7.0), grasp_radius_cm=8.0, height_cm=1.0,
    ),
    MaterialClass.PAPER: MaterialAppearance(
        color_bgr=(225, 225, 225), shape="rect", size_cm=(8.0, 6.0), grasp_radius_cm=7.0, height_cm=0.3,
    ),
}


def appearance_for(material: MaterialClass) -> MaterialAppearance:
    return MATERIAL_APPEARANCE[material]
