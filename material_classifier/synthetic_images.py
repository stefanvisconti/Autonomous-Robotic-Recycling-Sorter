"""
Generates synthetic test images with class-appropriate visual
characteristics (color, texture, specular highlights) for validating and
calibrating the classical CV classifier in classifier.py.

These are NOT meant to look like realistic photographs — they're
controlled test fixtures with known ground truth, deliberately built to
express the physical properties classifier.py's scoring rules are based
on (e.g. metal = bright + gray + a sharp specular streak; cardboard =
brown + fibrous texture; see classifier.py's module docstring for the
full reasoning). This plays the same role for material_classifier/ that
simulation/scenario_generator.py plays for the rest of the project:
letting a heuristic system be tested and tuned without needing a real
external dataset.
"""

from __future__ import annotations

import numpy as np
import cv2


def _blank_canvas(size=(400, 400), bg_value=235):
    return np.full((size[1], size[0], 3), bg_value, dtype=np.uint8)


def _add_noise(img, mask, sigma):
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    out = img.astype(np.float32)
    out[mask > 0] += noise[mask > 0]
    return np.clip(out, 0, 255).astype(np.uint8)


def make_metal_can_image(size=(400, 400), seed=0) -> np.ndarray:
    """A gray, low-saturation cylinder with a sharp vertical specular
    highlight streak — the hallmark of a curved reflective metal surface."""
    rng = np.random.default_rng(seed)
    img = _blank_canvas(size)
    cx, cy = size[0] // 2, size[1] // 2
    w, h = 110, 220

    mask = np.zeros(size[::-1], dtype=np.uint8)
    cv2.rectangle(mask, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), 255, -1)

    base_gray = 150
    cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), (base_gray,) * 3, -1)
    # Vertical shading gradient (curved-surface look) plus a bright streak.
    for dx in range(-w // 2, w // 2):
        shade = int(20 * np.cos(dx / (w / 2) * np.pi / 2))
        x = cx + dx
        cv2.line(img, (x, cy - h // 2), (x, cy + h // 2), (base_gray + shade,) * 3, 1)
    streak_x = cx - w // 6
    cv2.rectangle(img, (streak_x - 5, cy - h // 2 + 5), (streak_x + 5, cy + h // 2 - 5), (235, 235, 233), -1)

    img = _add_noise(img, mask, sigma=3)
    return img, mask


def make_glass_jar_image(size=(400, 400), seed=0) -> np.ndarray:
    """A pale, faintly-tinted circular shape with both a bright specular
    spot and a darker refracted band — the visual signature of
    transparency, distinct from metal's uniform reflectivity."""
    rng = np.random.default_rng(seed)
    img = _blank_canvas(size)
    cx, cy = size[0] // 2, size[1] // 2
    r = 95

    mask = np.zeros(size[::-1], dtype=np.uint8)
    cv2.circle(mask, (cx, cy), r, 255, -1)

    cv2.circle(img, (cx, cy), r, (225, 232, 220), -1)  # faint green-blue tint, high value
    # Darker refracted band along one edge — genuinely dark (comfortably
    # under the dark_ratio brightness threshold, not just a medium shade),
    ellipse_dark = (20, 25, 20)
    cv2.ellipse(img, (cx - r // 3, cy), (r // 3, r), 0, 0, 360, ellipse_dark, -1)
    # Sharp, sizeable bright specular highlight.
    cv2.circle(img, (cx + r // 3, cy - r // 3), r // 4, (255, 255, 255), -1)
    # Darker rim (glass edge refraction).
    cv2.circle(img, (cx, cy), r, (170, 180, 165), 4)

    img = _add_noise(img, mask, sigma=2)
    return img, mask


def make_plastic_bottle_image(size=(400, 400), seed=0, color_bgr=(50, 55, 190)) -> np.ndarray:
    """A vividly colored (high-saturation) smooth shape — consumer
    plastics are usually dyed a strong, saturated color, unlike the
    "natural" muted coloring of metal/glass/cardboard."""
    rng = np.random.default_rng(seed)
    img = _blank_canvas(size)
    cx, cy = size[0] // 2, size[1] // 2
    w, h = 100, 230

    mask = np.zeros(size[::-1], dtype=np.uint8)
    cv2.rectangle(mask, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), 255, -1)

    cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), color_bgr, -1)
    # A soft (not sharp) highlight — plastic is glossy but not mirror-like.
    overlay = img.copy()
    cv2.ellipse(overlay, (cx - w // 6, cy - h // 4), (18, 60), 0, 0, 360, (255, 255, 255), -1)
    img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)

    img = _add_noise(img, mask, sigma=4)
    return img, mask


def make_cardboard_image(size=(400, 400), seed=0) -> np.ndarray:
    """A muted tan, matte, fibrous/textured flat shape — low saturation
    like metal/glass, but distinguished by high edge density from visible
    corrugation and fiber texture rather than a smooth reflective surface.

    Note: a "rich" brown (e.g. BGR (70,120,165)) is actually HIGH
    saturation in HSV terms — saturation measures colorfulness relative
    to brightness, not perceived "muted-ness" — so real kraft cardboard's
    desaturated tan is closer to BGR (150, 175, 195): the channels are
    much closer together, giving true low saturation."""
    rng = np.random.default_rng(seed)
    img = _blank_canvas(size)
    cx, cy = size[0] // 2, size[1] // 2
    w, h = 240, 160

    mask = np.zeros(size[::-1], dtype=np.uint8)
    cv2.rectangle(mask, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), 255, -1)

    base_tan = (150, 175, 195)  # BGR, desaturated kraft tan
    cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), base_tan, -1)

    # Corrugation lines: alternating light/dark strokes with strong enough
    # contrast to register as real Canny edges even after the feature
    # pipeline's own smoothing.
    for x in range(cx - w // 2 + 4, cx + w // 2 - 4, 5):
        jitter = int(rng.integers(-1, 2))
        darker = rng.integers(0, 2) == 0
        delta = -38 if darker else 30
        line_color = tuple(int(np.clip(c + delta, 0, 255)) for c in base_tan)
        cv2.line(img, (x + jitter, cy - h // 2), (x + jitter, cy + h // 2), line_color, 1)

    img = _add_noise(img, mask, sigma=6)
    return img, mask


GENERATORS = {
    "metal": make_metal_can_image,
    "glass": make_glass_jar_image,
    "plastic": make_plastic_bottle_image,
    "paper_cardboard": make_cardboard_image,
}


def generate_all(seed: int = 0):
    """Return {label: (image_bgr, ground_truth_mask)} for all four classes."""
    return {label: gen(seed=seed) for label, gen in GENERATORS.items()}
