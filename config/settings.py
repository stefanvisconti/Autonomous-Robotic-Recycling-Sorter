"""
Central configuration for the Autonomous Robotic Recycling Sorter.

All tunable constants used across the perception, planning, and placement
modules live here so that a single file can be edited when porting the
system to new hardware (different arm link lengths, a different camera,
a different set of bins, etc).
"""

from dataclasses import dataclass, field
from enum import Enum


class MaterialClass(str, Enum):
    """The five recyclable object classes the system is trained to sort."""
    PLASTIC_BOTTLE = "plastic_bottle"
    ALUMINUM_CAN = "aluminum_can"
    GLASS_JAR = "glass_jar"
    CARDBOARD = "cardboard"
    PAPER = "paper"


# Maps each material class to the physical bin it should be placed in.
# Cardboard and paper share a bin, mirroring a typical curbside setup.
CLASS_TO_BIN = {
    MaterialClass.PLASTIC_BOTTLE: "plastic",
    MaterialClass.ALUMINUM_CAN: "metal",
    MaterialClass.GLASS_JAR: "glass",
    MaterialClass.CARDBOARD: "paper_cardboard",
    MaterialClass.PAPER: "paper_cardboard",
}

# Grasp strategy per class. "keypoint" = look up a predetermined keypoint
# (e.g. bottle neck) via the detector; "edge" = use Canny edge detection
# to find a graspable edge (flat/irregular objects like cardboard).
GRASP_STRATEGY = {
    MaterialClass.PLASTIC_BOTTLE: "keypoint",
    MaterialClass.ALUMINUM_CAN: "keypoint",
    MaterialClass.GLASS_JAR: "keypoint",
    MaterialClass.CARDBOARD: "edge",
    MaterialClass.PAPER: "edge",
}

# Approximate safe gripper closing force per class, in Newtons. Values are
# placeholders pending physical testing (see Section 6 of the report) but
# encode the ordering that matters: cans and jars need a gentler grip than
# a bottle or a folded sheet of cardboard.
MAX_GRIP_FORCE_N = {
    MaterialClass.PLASTIC_BOTTLE: 18.0,
    MaterialClass.ALUMINUM_CAN: 6.0,
    MaterialClass.GLASS_JAR: 10.0,
    MaterialClass.CARDBOARD: 25.0,
    MaterialClass.PAPER: 25.0,
}


@dataclass
class CameraConfig:
    """Overhead RGB camera parameters."""
    frame_width_px: int = 1280
    frame_height_px: int = 720
    # Physical side length of the ArUco marker used for pixel->cm calibration.
    aruco_marker_length_cm: float = 10.0
    aruco_dictionary: str = "DICT_5X5_50"
    # Fixed working height of the camera above the bin floor (cm). Because
    # the camera is rigidly mounted (see Section 2.3), this is constant and
    # the z-coordinate does not need to be estimated per-frame.
    camera_height_cm: float = 55.0
    # Physical diameter of the circular reference BLOB used to anchor the
    # world-coordinate origin (perception/coordinate_mapping.py). Knowing
    # this lets blob detection constrain its search to approximately the
    # expected pixel size, rather than accepting any sufficiently circular
    # dark shape in the frame — without this, a circular object elsewhere
    # in the scene (e.g. a round object waiting to be sorted) can be
    # mistaken for the reference dot if it happens to appear larger.
    reference_blob_diameter_cm: float = 5.0


@dataclass
class ArmConfig:
    """Three-link planar arm geometry and joint limits, in centimeters/radians."""
    link_lengths_cm: tuple = (30.0, 20.0, 15.0)
    # Joint angle limits (radians), matching the conventions of the
    # original dish-sorting arm: theta1 in [0, pi], theta2/theta3 in [-pi/2, pi/2].
    joint_limits: tuple = ((0.0, 3.14159), (-1.5708, 1.5708), (-1.5708, 1.5708))
    base_position_cm: tuple = (0.0, 0.0)


@dataclass
class DetectionConfig:
    """Object detector (classification stage) configuration."""
    model_weights: str = "weights/yolo_recycling.pt"
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    class_names: tuple = tuple(m.value for m in MaterialClass)


@dataclass
class GraspDetectionConfig:
    """Grasp-point keypoint detector configuration (class-conditioned)."""
    model_weights: str = "weights/yolo_grasp_points.pt"
    confidence_threshold: float = 0.25


@dataclass
class EdgeDetectionConfig:
    """Canny edge-detection parameters for cardboard/paper grasp points."""
    gaussian_blur_kernel: int = 5
    canny_low_threshold: int = 75
    canny_high_threshold: int = 225


@dataclass
class DepthConfig:
    """Monocular depth estimation (accessibility ranking) configuration."""
    model_type: str = "DPT_Large"  # MiDaS model variant
    occlusion_penalty_weight: float = 0.4  # see accessibility.py


@dataclass
class PoseConfig:
    """6D pose estimation (Gen6D-style) configuration."""
    num_reference_views: int = 32
    refine_iterations: int = 3


@dataclass
class SystemConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    arm: ArmConfig = field(default_factory=ArmConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    grasp: GraspDetectionConfig = field(default_factory=GraspDetectionConfig)
    edges: EdgeDetectionConfig = field(default_factory=EdgeDetectionConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)


DEFAULT_CONFIG = SystemConfig()
