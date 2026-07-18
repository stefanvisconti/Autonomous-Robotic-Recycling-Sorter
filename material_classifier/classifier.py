"""
Classifies a single segmented region into one of four material classes:
plastic, metal, glass, or paper_cardboard (the same four bin categories
used throughout the rest of this project — see
config/settings.py:CLASS_TO_BIN).

History: this started out as a purely hand-specified linear scoring
model, tuned only against the controlled synthetic fixtures in
synthetic_images.py, because no real recyclables photos existed yet. That
version hit 100% on synthetic validation but performed poorly on real
photographs (input2.jpg, input3.jpeg) — it defaulted almost everything to
paper_cardboard. The scoring weights below are now *fit* rather than
hand-picked: a multinomial logistic regression (softmax) trained by
train_classifier.py over the same synthetic fixtures plus labeled crops
from real photographs (training_data.py). See trained_weights.py (
auto-generated, do not hand-edit) for the actual numbers, and rerun
train_classifier.py to refit after labeling more real examples.

This is still a transparent linear scoring model over the 12 features in
features.py, not a deep/black-box classifier — there is no network access
and no GPU needed at inference time, which matters because it needs to
actually run today, unlike yolo_backend.py (which requires fine-tuned
weights that don't exist yet; see that module's docstring). It remains a
*placeholder* pending real trained weights for perception/classification.py,
not a long-term replacement for that YOLO-based detector — see this
package's README for that distinction.

Reasoning connecting each feature to each material (the physical intuition
the fit weights were expected to roughly recover, and did — see
trained_weights.py):

  METAL   — high brightness (mean_value) from a reflective surface, LOW
            saturation (bare metal reads as gray/silver, not richly
            colored), a high specular_ratio (sharp bright highlights from
            a curved reflective can), and low edge_density (a smooth
            surface, few internal texture edges).

  GLASS   — transparency and refraction produce BOTH very bright
            highlights AND darker refracted/shadowed regions in the same
            object, so glass scores high on value_std (brightness
            variance) and on having *both* specular_ratio and dark_ratio
            elevated together, with generally low-to-moderate saturation
            (glass itself is usually clear/lightly tinted) and smooth
            (low) edge_density.

  PLASTIC — high saturation (consumer plastics are usually vividly
            colored — this is the strongest single discriminating
            feature against metal/glass/cardboard, all of which trend
            toward low-saturation, "natural" coloring), moderate
            brightness, and low-to-moderate edge_density (smooth molded
            surface).

  PAPER_CARDBOARD — low saturation (kraft brown or white), but HIGH
            edge_density from visible fiber/corrugation texture and
            folds, a duller/lower specular_ratio (matte, not
            reflective), and typically a more elongated or irregular
            shape (aspect_ratio) than a molded container.

Each region's 12-dimensional feature vector is standardized (z-scored)
against the training set's mean/std, scored linearly against all four
classes, and passed through a softmax to produce confidences that sum to
1.0 across the four classes; the arg-max becomes the predicted label.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from material_classifier.features import RegionFeatures
from material_classifier import trained_weights as tw

MATERIAL_LABELS = ("plastic", "metal", "glass", "paper_cardboard")

assert tw.MATERIAL_LABELS == MATERIAL_LABELS, (
    "trained_weights.py was generated for a different label order than "
    "this module expects — rerun train_classifier.py."
)


@dataclass
class ClassificationResult:
    label: str
    confidence: float
    scores: Dict[str, float]  # full confidence distribution over all 4 classes


def _feature_vector(f: RegionFeatures) -> np.ndarray:
    return np.array([getattr(f, name) for name in tw.FEATURE_NAMES], dtype=np.float64)


def classify_region(features: RegionFeatures, temperature: float = 1.0) -> ClassificationResult:
    """
    Score `features` against all four material classes and return the
    winning label plus a full softmax confidence distribution.

    `temperature` controls how "peaked" the softmax is: lower values
    produce more confident (closer to 1.0 or 0.0) outputs for the same
    underlying score gaps. 1.0 is a reasonable default; it does not need
    tuning for correctness, only for how conservatively confidence values
    should be reported.
    """
    x = _feature_vector(features)
    x_standardized = (x - tw.FEATURE_MEAN) / tw.FEATURE_STD
    raw_scores = x_standardized @ tw.WEIGHTS + tw.BIAS  # shape (4,), one per MATERIAL_LABELS entry

    values = raw_scores / temperature
    values = values - values.max()  # numerically stable softmax
    exp_values = np.exp(values)
    probabilities = exp_values / exp_values.sum()

    scores = {label: float(p) for label, p in zip(MATERIAL_LABELS, probabilities)}
    best_label = max(scores, key=scores.get)
    return ClassificationResult(label=best_label, confidence=scores[best_label], scores=scores)
