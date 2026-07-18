"""
Generates randomized simulated mixed-bin scenes.

Mirrors the four test-scenario difficulty levels used in Section 6.1 of the
report (separated with no occlusion -> close together with heavy occlusion
and mixed orientations), so the same kind of progression used to evaluate
the real dish-sorting system's classifier can be used here to exercise the
simulated pipeline.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from config.settings import MaterialClass
from simulation.objects import SimObject, appearance_for
from simulation.world import SimWorld, SinkRegion

ALL_MATERIALS = list(MaterialClass)


def _footprint_radius_cm(material) -> float:
    """Approximate radius (cm) used for overlap spacing. Circles use their
    true radius; rectangles use half their longer side, which is a looser
    (less conservative) approximation than using the full side length,
    since most placements aren't worst-case axis-aligned collisions."""
    appearance = appearance_for(material)
    if appearance.shape == "circle":
        return appearance.size_cm[0]
    return max(appearance.size_cm) / 2.0


def _overlaps(x, y, material, placed: List[SimObject], min_gap_cm: float) -> bool:
    footprint = _footprint_radius_cm(material)
    for obj in placed:
        other_footprint = _footprint_radius_cm(obj.material)
        min_dist = footprint + other_footprint + min_gap_cm
        if ((obj.x_cm - x) ** 2 + (obj.y_cm - y) ** 2) ** 0.5 < min_dist:
            return True
    return False


def generate_scenario(
    n_objects: int = 5,
    difficulty: int = 1,
    sink: Optional[SinkRegion] = None,
    materials: Optional[List[MaterialClass]] = None,
    seed: Optional[int] = None,
) -> SimWorld:
    """
    Build a SimWorld with `n_objects` randomly placed recyclables.

    `difficulty` follows the same 1-4 progression as the report's
    Section 6.1 test scenarios:
      1 - objects well separated, no overlap, upright orientation
      2 - closer together, slight overlap allowed, upright orientation
      3 - closer still, more overlap, random orientation
      4 - tightly packed, heavy overlap allowed, random orientation

    `materials`, if given, is treated as an explicit assignment: the i-th
    object placed uses `materials[i]` (its length must equal `n_objects`).
    If omitted, each object's class is drawn uniformly at random from all
    five material classes (with repetition).

    Objects that can't be placed without violating the difficulty level's
    minimum-gap constraint after a bounded number of attempts are skipped
    (rather than looping forever), so `n_objects` is an upper bound, not a
    guarantee, at high difficulty with a small sink.
    """
    rng = np.random.default_rng(seed)
    sink = sink or SinkRegion()

    explicit_materials = materials is not None
    if explicit_materials and len(materials) != n_objects:
        raise ValueError(
            f"materials has {len(materials)} entries but n_objects={n_objects}; "
            "pass one material per object, or omit `materials` for random assignment."
        )
    material_pool = materials if explicit_materials else ALL_MATERIALS

    min_gap_by_difficulty = {1: 2.0, 2: 0.5, 3: -1.0, 4: -2.5}
    min_gap_cm = min_gap_by_difficulty.get(difficulty, 1.0)
    allow_rotation = difficulty >= 3

    world = SimWorld(sink=sink)
    placed: List[SimObject] = []

    max_attempts_per_object = 150
    for i in range(n_objects):
        material = material_pool[i] if explicit_materials else material_pool[rng.integers(0, len(material_pool))]
        for _attempt in range(max_attempts_per_object):
            x = rng.uniform(sink.x_min_cm, sink.x_max_cm)
            y = rng.uniform(sink.y_min_cm, sink.y_max_cm)
            if not _overlaps(x, y, material, placed, min_gap_cm):
                rotation = float(rng.uniform(-60, 60)) if allow_rotation else 0.0
                obj = SimObject(material=material, x_cm=x, y_cm=y, rotation_deg=rotation)
                placed.append(obj)
                world.add_object(obj)
                break
        # If no valid position was found after max_attempts_per_object,
        # this object is simply skipped (sink is "full enough").

    return world


def generate_one_of_each(
    sink: Optional[SinkRegion] = None,
    seed: Optional[int] = None,
) -> SimWorld:
    """Convenience scenario with exactly one object of each of the five
    material classes, well separated (difficulty 1) — useful as a smoke
    test that every class's grasp strategy gets exercised at least once."""
    return generate_scenario(
        n_objects=len(ALL_MATERIALS),
        difficulty=1,
        sink=sink,
        materials=list(ALL_MATERIALS),
        seed=seed,
    )
