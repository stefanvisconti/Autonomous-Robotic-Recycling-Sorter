"""
3D visualization renderer, used exclusively for human-facing GIF export
(simulation/sim_robot.py's save_gif). This is deliberately separate from
simulation/renderer.py's flat top-down camera view: the pipeline's actual
perception stack (ArUco/BLOB calibration, classification, grasp-point
estimation) always operates on the flat overhead frame from renderer.py,
matching the report's monocular-overhead-camera design — nothing about
that changes here. This module exists only to make the *animated summary*
of a run easier to watch, by rendering each recorded WorldSnapshot from an
angled 3D perspective instead of a top-down photograph.

The arm is visualized as a SCARA-style robot: three links moving in a
horizontal plane elevated above the table (ARM_PLANE_Z_CM), with a
vertical column down to the base and a vertical "reach" from the
end-effector down to table height — a reasonable and common real-world
interpretation of a 3-link *planar* arm (planning/kinematics.py never
models a z-axis, since it doesn't need to for IK/grasping), rather than an
arbitrary artistic license.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from config.settings import ArmConfig, DEFAULT_CONFIG
from placement.bin_placement import DEFAULT_BIN_LAYOUTS
from simulation.objects import SimObject, appearance_for
from simulation.world import WorldSnapshot, SinkRegion

# Fixed axis limits (world-frame centimeters) so the camera framing never
# jumps between frames of the same GIF. Chosen to comfortably contain the
# sink, all four bins, and the arm's working sweep.
XLIM = (-42.0, 50.0)
YLIM = (-10.0, 50.0)
ZLIM = (0.0, 30.0)

ARM_PLANE_Z_CM = 22.0   # height of the arm's horizontal working plane
GRIPPER_DOWN_Z_CM = 2.0  # how far the gripper "reaches down" to table height
BASE_COLUMN_RADIUS_CM = 2.5

BIN_WALL_HEIGHT_CM = 6.0
SINK_WALL_HEIGHT_CM = 4.0

# Dark "workshop" color palette — dark slate background and floor, a light
# grid for depth reference, and a black-body/gold-joint arm, matching the
# reference look requested for the GIF. Object/bin colors are otherwise
# unchanged (still per-material, for classification legibility), but are
# drawn with a light edge so they read clearly against the dark floor.
BACKGROUND_COLOR = "#26272c"
FLOOR_COLOR = "#313238"
GRID_LINE_COLOR = "#5a5c64"
GRID_STEP_CM = 10.0
LABEL_COLOR = "#d9dadf"
ARM_BODY_COLOR = "#111214"      # black structural links/base/gripper column
ARM_BODY_HIGHLIGHT = "#3a3b40"  # subtle edge highlight on black parts
ARM_JOINT_COLOR = "#e8b923"     # gold joints
ARM_JOINT_EDGE = "#8a6a10"
GRIPPER_OPEN_COLOR = "#e8b923"  # gold when open
GRIPPER_CLOSED_COLOR = "#e05a3a"  # warm ember-orange when closed
OBJECT_EDGE_COLOR = "#d9dadf"
CONTAINER_WALL_ALPHA = 0.22  # "slightly translucent, but mostly transparent"

# Explicit draw-order tiers (lowest drawn first / furthest back). matplotlib's
# mplot3d only *approximates* depth ordering across separate artists — it's
# a per-artist heuristic, not a true per-pixel z-buffer — which is unreliable
# once one of those artists (the floor) is a single large multi-face
# collection spanning the whole scene. render_frame_3d disables that
# automatic computation (ax.computed_zorder = False) and relies entirely on
# these explicit tiers instead, guaranteeing the floor always renders behind
# everything else, and container walls always render in front of (covering)
# whatever is placed inside them, regardless of camera angle.
FLOOR_ZORDER = 0
BACK_WALL_ZORDER = 2
OBJECT_ZORDER = 5
CONTAINER_WALL_ZORDER = 7
CONTAINER_EDGE_ZORDER = 8
ARM_ZORDER = 10


def _camera_direction_xy(elev: float, azim: float) -> np.ndarray:
    """
    Unit vector (x, y) pointing from the scene origin toward the camera,
    given the same elev/azim convention as Axes3D.view_init. Only the
    horizontal component is needed since every container wall here is a
    vertical plane — a wall's outward normal is purely horizontal, so
    only the horizontal component of the camera direction determines
    whether that wall faces toward or away from the camera.
    """
    elev_rad = np.radians(elev)
    azim_rad = np.radians(azim)
    cx = np.cos(elev_rad) * np.cos(azim_rad)
    cy = np.cos(elev_rad) * np.sin(azim_rad)
    norm = np.hypot(cx, cy)
    if norm < 1e-9:
        return np.array([1.0, 0.0])  # camera looking straight down; arbitrary but stable
    return np.array([cx / norm, cy / norm])


def _bgr_to_mpl(bgr):
    return (bgr[2] / 255.0, bgr[1] / 255.0, bgr[0] / 255.0)


def _box_vertices(cx, cy, z0, width, depth, height, rotation_deg=0.0):
    """Return the 8 vertices of an axis-aligned-then-rotated box centered
    at (cx, cy), spanning z0 to z0+height, rotated about its own center by
    rotation_deg around the z-axis."""
    hw, hd = width / 2.0, depth / 2.0
    corners_xy = np.array([
        [-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd],
    ])
    theta = np.radians(rotation_deg)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    corners_xy = corners_xy @ rot.T
    corners_xy += np.array([cx, cy])

    bottom = [(x, y, z0) for x, y in corners_xy]
    top = [(x, y, z0 + height) for x, y in corners_xy]
    return bottom, top


def _box_faces(bottom, top):
    """Return the 6 quad faces of a box given its bottom/top vertex rings."""
    faces = [bottom, top]
    for i in range(4):
        j = (i + 1) % 4
        faces.append([bottom[i], bottom[j], top[j], top[i]])
    return faces


def _draw_box(ax, cx, cy, z0, width, depth, height, rotation_deg, color, alpha=1.0, edgecolor=OBJECT_EDGE_COLOR, linewidth=0.4, zorder=5):
    bottom, top = _box_vertices(cx, cy, z0, width, depth, height, rotation_deg)
    faces = _box_faces(bottom, top)
    poly = Poly3DCollection(faces, facecolors=color, edgecolors=edgecolor, linewidths=linewidth, alpha=alpha)
    poly.set_zorder(zorder)
    ax.add_collection3d(poly)


def _draw_cylinder(ax, cx, cy, z0, radius, height, color, alpha=1.0, n_sides=16, edgecolor=OBJECT_EDGE_COLOR, linewidth=0.3, zorder=5):
    theta = np.linspace(0, 2 * np.pi, n_sides, endpoint=False)
    xs = cx + radius * np.cos(theta)
    ys = cy + radius * np.sin(theta)
    bottom = list(zip(xs, ys, [z0] * n_sides))
    top = list(zip(xs, ys, [z0 + height] * n_sides))

    faces = [bottom, top]
    for i in range(n_sides):
        j = (i + 1) % n_sides
        faces.append([bottom[i], bottom[j], top[j], top[i]])
    poly = Poly3DCollection(faces, facecolors=color, edgecolors=edgecolor, linewidths=linewidth, alpha=alpha)
    poly.set_zorder(zorder)
    ax.add_collection3d(poly)


def _draw_object_3d(ax, obj: SimObject, z0: float = 0.0):
    appearance = appearance_for(obj.material)
    color = _bgr_to_mpl(appearance.color_bgr)
    if appearance.shape == "circle":
        _draw_cylinder(ax, obj.x_cm, obj.y_cm, z0, appearance.size_cm[0], appearance.height_cm, color, zorder=OBJECT_ZORDER)
    else:
        w, d = appearance.size_cm
        _draw_box(ax, obj.x_cm, obj.y_cm, z0, w, d, appearance.height_cm, obj.rotation_deg, color, zorder=OBJECT_ZORDER)


def _draw_floor_grid(ax, xlim, ylim, step, floor_color, line_color):
    """
    Draw the tabletop as a grid of small quads whose cell borders double as
    the reference grid lines. Baking the grid into the same Poly3DCollection
    as the floor face guarantees correct rendering — drawing the grid as
    separate line3D artists just above the floor surface is unreliable in
    matplotlib's 3D backend, since artist-to-artist depth sorting there is
    an approximation (per-artist centroid distance), not a true per-pixel
    z-buffer, so thin lines and a large opaque surface can occlude each
    other inconsistently from frame to frame.
    """
    x0 = np.floor(xlim[0] / step) * step
    x1 = np.ceil(xlim[1] / step) * step
    y0 = np.floor(ylim[0] / step) * step
    y1 = np.ceil(ylim[1] / step) * step
    xs = np.arange(x0, x1 + 1e-6, step)
    ys = np.arange(y0, y1 + 1e-6, step)

    faces = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            faces.append([
                (xs[i], ys[j], 0.0),
                (xs[i + 1], ys[j], 0.0),
                (xs[i + 1], ys[j + 1], 0.0),
                (xs[i], ys[j + 1], 0.0),
            ])
    poly = Poly3DCollection(faces, facecolors=floor_color, edgecolors=line_color, linewidths=0.6)
    poly.set_zorder(FLOOR_ZORDER)
    ax.add_collection3d(poly)


def _draw_open_box_outline(ax, x0, y0, x1, y1, wall_height, color, camera_dir_xy, label=None):
    """Draw an open-topped box (four translucent walls, no lid, no floor)
    — used for the sink and the four sorted bins. Three things are drawn:

    1. Front-facing wall(s) — the wall(s) whose outward normal points
       generally toward the camera — as a mostly-transparent
       Poly3DCollection at CONTAINER_WALL_ZORDER, which sits above
       OBJECT_ZORDER. Because matplotlib's automatic depth sorting is
       disabled (ax.computed_zorder = False in render_frame_3d), this
       guarantees only the near wall(s) render over whatever is placed
       inside the container — matching a real translucent bin, where you
       see objects *through* the near wall — while low alpha keeps it
       "mostly transparent".
    2. Back-facing wall(s) at BACK_WALL_ZORDER, below OBJECT_ZORDER, so
       the far side of the container never covers its contents.
    3. Crisp wireframe edges on top of both, so the container's outline
       stays sharply readable rather than dissolving into the same soft
       tint as the walls.
    """
    xs = [x0, x1, x1, x0, x0]
    ys = [y0, y0, y1, y1, y0]
    # Outward normal for each of the 4 walls, in the same order as the
    # edges formed by consecutive (xs, ys) points below.
    normals = [(0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)]

    front_faces, back_faces = [], []
    for i in range(4):
        j = i + 1
        face = [
            (xs[i], ys[i], 0.0),
            (xs[j], ys[j], 0.0),
            (xs[j], ys[j], wall_height),
            (xs[i], ys[i], wall_height),
        ]
        nx, ny = normals[i]
        facing_camera = (nx * camera_dir_xy[0] + ny * camera_dir_xy[1]) > 0
        (front_faces if facing_camera else back_faces).append(face)

    if front_faces:
        walls_front = Poly3DCollection(front_faces, facecolors=color, edgecolors="none", alpha=CONTAINER_WALL_ALPHA)
        walls_front.set_zorder(CONTAINER_WALL_ZORDER)
        ax.add_collection3d(walls_front)
    if back_faces:
        walls_back = Poly3DCollection(back_faces, facecolors=color, edgecolors="none", alpha=CONTAINER_WALL_ALPHA)
        walls_back.set_zorder(BACK_WALL_ZORDER)
        ax.add_collection3d(walls_back)

    # Bottom outline (on the table) and top outline (rim), plus vertical
    # corner edges, drawn as thin line3D segments for a crisp "crate" look.
    ax.plot(xs, ys, [0] * 5, color=color, linewidth=1.3, zorder=CONTAINER_EDGE_ZORDER)
    ax.plot(xs, ys, [wall_height] * 5, color=color, linewidth=1.3, zorder=CONTAINER_EDGE_ZORDER)
    for x, y in zip(xs[:-1], ys[:-1]):
        ax.plot([x, x], [y, y], [0, wall_height], color=color, linewidth=1.0, zorder=CONTAINER_EDGE_ZORDER)

    if label:
        ax.text(x0, y0, wall_height + 2.0, label,
                 color=LABEL_COLOR, fontsize=8, ha="left", weight="bold", zorder=CONTAINER_EDGE_ZORDER)


def _draw_arm_3d(ax, snapshot: WorldSnapshot, arm_cfg: ArmConfig):
    l1, l2, l3 = arm_cfg.link_lengths_cm
    t1, t2, t3 = snapshot.joints.theta1, snapshot.joints.theta2, snapshot.joints.theta3

    base = np.array([0.0, 0.0])
    j1 = base + np.array([l1 * np.cos(t1), l1 * np.sin(t1)])
    j2 = j1 + np.array([l2 * np.cos(t1 + t2), l2 * np.sin(t1 + t2)])
    ee = j2 + np.array([l3 * np.cos(t1 + t2 + t3), l3 * np.sin(t1 + t2 + t3)])

    z = ARM_PLANE_Z_CM

    # Vertical support column from the table up to the arm's working plane
    # — black body, matching the reference image's dark structural mass.
    _draw_cylinder(ax, base[0], base[1], 0.0, BASE_COLUMN_RADIUS_CM, z,
                    color=ARM_BODY_COLOR, alpha=1.0, n_sides=12, edgecolor=ARM_BODY_HIGHLIGHT, linewidth=0.6,
                    zorder=ARM_ZORDER)

    # The three links, drawn as thick black rods in the horizontal working
    # plane, with gold spheres at each joint — echoing the reference
    # image's black-link/gold-joint robot arm.
    points = [base, j1, j2, ee]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [z] * 4
    ax.plot(xs, ys, zs, color=ARM_BODY_COLOR, linewidth=5, solid_capstyle="round", zorder=ARM_ZORDER)
    ax.plot(xs, ys, zs, color=ARM_BODY_HIGHLIGHT, linewidth=1.2, solid_capstyle="round", zorder=ARM_ZORDER)  # thin highlight stripe
    for p in points[:-1]:
        ax.scatter([p[0]], [p[1]], [z], color=ARM_JOINT_COLOR, edgecolors=ARM_JOINT_EDGE,
                   linewidths=0.8, s=55, depthshade=False, zorder=ARM_ZORDER)

    # Gripper: a vertical black reach from the arm plane down to table
    # height, with a joint-colored tip — gold when open, ember-orange when
    # closed (kept distinct from the neutral gold so grasp state is still
    # readable at a glance).
    grip_color = GRIPPER_CLOSED_COLOR if snapshot.gripper_closed else GRIPPER_OPEN_COLOR
    grip_bottom_z = GRIPPER_DOWN_Z_CM
    ax.plot([ee[0], ee[0]], [ee[1], ee[1]], [z, grip_bottom_z], color=ARM_BODY_COLOR, linewidth=3, zorder=ARM_ZORDER)
    ax.scatter([ee[0]], [ee[1]], [grip_bottom_z], color=grip_color, edgecolors=ARM_JOINT_EDGE,
               linewidths=0.8, s=70, depthshade=False, zorder=ARM_ZORDER)

    return ee, grip_bottom_z


def render_frame_3d(
    snapshot: WorldSnapshot,
    arm_cfg: ArmConfig = DEFAULT_CONFIG.arm,
    sink: Optional[SinkRegion] = None,
    elev: float = 28,
    azim: float = -60,
    figsize: Tuple[float, float] = (7.0, 5.6),
    dpi: int = 100,
) -> np.ndarray:
    """
    Render one WorldSnapshot from an angled 3D perspective and return an
    RGB uint8 image array, suitable for GIF encoding.
    """
    sink = sink or SinkRegion()

    fig = plt.figure(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor(BACKGROUND_COLOR)
    ax = fig.add_subplot(111, projection="3d")
    # By default mplot3d tries to auto-compute per-artist depth order every
    # frame, which is only an approximation (based on each artist's average
    # distance to the camera) and becomes unreliable once one artist (the
    # floor) is a single collection spanning the entire scene — this is
    # what caused the floor to intermittently render in front of objects.
    # Disabling it and relying purely on the explicit zorder tiers above
    # (FLOOR_ZORDER < CONTAINER_ZORDER < OBJECT_ZORDER < ARM_ZORDER) makes
    # the draw order deterministic instead.
    ax.computed_zorder = False
    ax.set_facecolor(BACKGROUND_COLOR)
    # 3D axes render a background "pane" behind each wall even with the
    # axis lines/ticks hidden; color those to match so no default-white
    # rectangle shows through at the edges of the scene.
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0, 0, 0, 0))
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_zlim(*ZLIM)
    ax.set_box_aspect((XLIM[1] - XLIM[0], YLIM[1] - YLIM[0], (ZLIM[1] - ZLIM[0]) * 1.6))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    # Table surface: dark floor with a light reference grid baked into the
    # mesh cell edges, matching the requested workshop look.
    _draw_floor_grid(ax, XLIM, YLIM, GRID_STEP_CM, FLOOR_COLOR, GRID_LINE_COLOR)

    camera_dir_xy = _camera_direction_xy(elev, azim)

    # Sink and the four sorted bins, drawn as open trays.
    _draw_open_box_outline(ax, sink.x_min_cm, sink.y_min_cm, sink.x_max_cm, sink.y_max_cm,
                            SINK_WALL_HEIGHT_CM, color="#5b9bd5", camera_dir_xy=camera_dir_xy, label="mixed bin")
    for name, layout in DEFAULT_BIN_LAYOUTS.items():
        margin = layout.spacing_cm * 0.6
        x0 = layout.origin_cm[0] - margin
        y0 = layout.origin_cm[1] - margin
        x1 = layout.origin_cm[0] + (layout.cols - 1) * layout.spacing_cm + margin
        y1 = layout.origin_cm[1] + (layout.rows - 1) * layout.spacing_cm + margin
        _draw_open_box_outline(ax, x0, y0, x1, y1, BIN_WALL_HEIGHT_CM, color="#9a9ca5",
                                camera_dir_xy=camera_dir_xy, label=name)

    # Objects still in the sink, and objects already placed in bins.
    for obj in snapshot.sink_objects:
        _draw_object_3d(ax, obj, z0=0.0)
    for obj in snapshot.placed_objects:
        _draw_object_3d(ax, obj, z0=0.0)

    # The arm (and, if it's holding something, the held object at the
    # gripper tip rather than at its stale ground position).
    ee, grip_z = _draw_arm_3d(ax, snapshot, arm_cfg)
    if snapshot.held_object is not None:
        held = snapshot.held_object
        held_render = SimObject(
            material=held.material, x_cm=ee[0], y_cm=ee[1], rotation_deg=held.rotation_deg,
        )
        appearance = appearance_for(held.material)
        _draw_object_3d(ax, held_render, z0=max(0.0, grip_z - appearance.height_cm / 2.0))

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    rgb = buf[:, :, :3].copy()
    plt.close(fig)
    return rgb
