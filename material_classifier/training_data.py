"""
Labeled real-world training crops used by train_classifier.py to fit
classifier.py's weights, on top of the synthetic fixtures in
synthetic_images.py.

Each entry is (image_path, bbox, label). `image_path` is relative to the
repository root. `bbox` is (x_min, y_min, x_max, y_max) in pixel
coordinates of the full image, hand-picked by visual inspection so each
crop contains (mostly) one object of the given material. A little bit of
a neighboring object bleeding into the edge of a crop is fine and even
useful -- real photos are messy, and the classifier needs to tolerate
that, not just clean synthetic fixtures.

To add more training data: open the image, note the pixel box around a
single object, append an entry below with its true material label, and
rerun `python material_classifier/train_classifier.py`.
"""

from __future__ import annotations

from typing import List, Tuple

TrainingCrop = Tuple[str, Tuple[int, int, int, int], str]

TRAINING_CROPS: List[TrainingCrop] = [
    # --- input3.jpeg: cardboard stack, newspapers, plastic bottle, tub,
    # two crushed cans, a glass bottle, and a plastic jug on a clean
    # light background ---
    ("input3.jpeg", (60, 440, 560, 810), "paper_cardboard"),   # stacked cardboard
    ("input3.jpeg", (545, 610, 945, 810), "paper_cardboard"),  # stacked newspaper
    ("input3.jpeg", (965, 410, 1100, 800), "plastic"),         # water bottle
    ("input3.jpeg", (1105, 600, 1260, 800), "plastic"),        # plastic tub + lid
    ("input3.jpeg", (1290, 540, 1430, 810), "metal"),          # crushed can (left)
    ("input3.jpeg", (1425, 560, 1560, 810), "metal"),          # crushed can (right)
    ("input3.jpeg", (1440, 340, 1545, 660), "glass"),          # glass bottle
    ("input3.jpeg", (1600, 390, 1797, 810), "plastic"),        # plastic jug

    # --- test_input.jpeg: glass bottle, crushed can, cardboard box,
    # newspaper stack, plastic jug on a light background ---
    ("test_input.jpeg", (468, 414, 828, 1494), "glass"),
    ("test_input.jpeg", (936, 1044, 1242, 1494), "metal"),
    ("test_input.jpeg", (1314, 720, 2034, 1440), "paper_cardboard"),
    ("test_input.jpeg", (1944, 1242, 3114, 1494), "paper_cardboard"),
    ("test_input.jpeg", (2484, 378, 3078, 1494), "plastic"),

    # --- input2.jpg: an overhead photo of a mixed recycling pile, no
    # visible background at all -- these small crops are used whole
    # (no re-segmentation possible), which is intentional: it's exactly
    # the cluttered, unevenly-lit real-world case the classifier was
    # weakest on ---
    ("input2.jpg", (80, 0, 130, 35), "metal"),     # tin can rim
    ("input2.jpg", (350, 120, 400, 160), "metal"),  # tin can lid
    ("input2.jpg", (130, 0, 200, 80), "plastic"),   # blue bottle
    ("input2.jpg", (60, 160, 140, 230), "plastic"), # magenta bottle
    ("input2.jpg", (280, 0, 320, 35), "plastic"),   # yellow bottle
    ("input2.jpg", (280, 80, 360, 200), "glass"),   # green glass bottle
]
