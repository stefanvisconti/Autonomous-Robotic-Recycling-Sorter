"""
Stage 7 — Bin placement.

A non-AI, rule-based placement algorithm, matching the brute-force approach
used for dishwasher-slot placement in the original system (Section 5.7 of
that report) but simplified for this design: each material class maps to
one of four fixed bins (Section 2.2), and slots within a bin are filled in
row-major order until the bin is marked full.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from config.settings import CLASS_TO_BIN, MaterialClass


@dataclass
class BinSlot:
    bin_name: str
    slot_index: int
    position_cm: Tuple[float, float]
    occupied: bool = False


@dataclass
class BinLayout:
    """
    Defines the fixed physical slot grid for one output bin. `origin_cm` is
    the world-coordinate position (relative to the same reference point
    used by perception/coordinate_mapping.py) of the first slot; slots are
    laid out in a grid with the given spacing.
    """
    bin_name: str
    origin_cm: Tuple[float, float]
    rows: int
    cols: int
    spacing_cm: float

    def generate_slots(self) -> List[BinSlot]:
        slots = []
        idx = 0
        for r in range(self.rows):
            for c in range(self.cols):
                x = self.origin_cm[0] + c * self.spacing_cm
                y = self.origin_cm[1] + r * self.spacing_cm
                slots.append(BinSlot(bin_name=self.bin_name, slot_index=idx, position_cm=(x, y)))
                idx += 1
        return slots


# Default bin layouts. These coordinates were chosen (and validated against
# planning/ik_numerical.py) to sit within the arm's ~65 cm maximum reach
# (config.settings.ArmConfig, link lengths 30+20+15 cm) so that a simulated
# or physical arm can actually transit to every slot, not just to objects in
# the mixed bin. Adjust origin_cm/rows/cols/spacing_cm to match real
# physical bin dimensions and positions once hardware is available (see
# Section 6.7 limitations regarding average-size slot assumptions).
DEFAULT_BIN_LAYOUTS: Dict[str, BinLayout] = {
    "plastic": BinLayout("plastic", origin_cm=(20.0, 15.0), rows=2, cols=2, spacing_cm=5.0),
    "metal": BinLayout("metal", origin_cm=(35.0, 15.0), rows=2, cols=2, spacing_cm=5.0),
    "glass": BinLayout("glass", origin_cm=(20.0, 35.0), rows=2, cols=2, spacing_cm=5.0),
    "paper_cardboard": BinLayout("paper_cardboard", origin_cm=(35.0, 35.0), rows=2, cols=2, spacing_cm=5.0),
}


class BinPlacementManager:
    """
    Tracks slot occupancy across all bins for the current sorting session
    and hands out the next free slot for a given material class.
    """

    def __init__(self, layouts: Dict[str, BinLayout] = None):
        self.layouts = layouts or DEFAULT_BIN_LAYOUTS
        self.slots: Dict[str, List[BinSlot]] = {
            name: layout.generate_slots() for name, layout in self.layouts.items()
        }

    def next_slot(self, material: MaterialClass) -> Optional[BinSlot]:
        """
        Return (and mark occupied) the next free slot for the bin
        corresponding to `material`, or None if that bin is full.
        """
        bin_name = CLASS_TO_BIN[material]
        for slot in self.slots[bin_name]:
            if not slot.occupied:
                slot.occupied = True
                return slot
        return None  # bin full — see limitations in Section 6.7

    def occupancy_summary(self) -> Dict[str, Tuple[int, int]]:
        """Return {bin_name: (occupied_count, total_count)} for monitoring/logging."""
        return {
            name: (sum(1 for s in slots if s.occupied), len(slots))
            for name, slots in self.slots.items()
        }

    def reset(self) -> None:
        for slots in self.slots.values():
            for slot in slots:
                slot.occupied = False
