#!/usr/bin/env python3
"""
Fits classifier.py's scoring weights from labeled data, instead of hand
picking them.

classifier.py started out as a purely hand-specified linear scorer (see
its module docstring's history note) because no real recyclables photos
existed yet, only the controlled fixtures in synthetic_images.py. Once
real photos became available (training_data.py), hand-tuning stopped
being good enough -- the classifier was defaulting almost everything to
paper_cardboard on real photos. This script replaces the hand-picked
coefficients with a multinomial logistic regression (softmax) model fit
on:

  1. synthetic_images.py's four generators, across many seeds, plus
     hue-varied plastic bottles (mirrors the report's 8-color robustness
     check) -- a broad, cheap prior over "clean" per-class appearance.
  2. training_data.py's real-world crops from actual photographs
     (input2.jpg, input3.jpeg, test_input.jpeg) -- the actual target
     distribution, and the reason this script exists. Real samples are
     upweighted heavily in the loss (see REAL_WEIGHT_MULTIPLIER) so the
     fit prioritizes real photos over synthetic ones when they disagree.

Usage:
    python material_classifier/train_classifier.py

Writes material_classifier/trained_weights.py (plain numpy-free constants,
so classifier.py stays dependency-free at runtime -- no pickle, no
network, no GPU). Re-run this whenever training_data.py gains more
labeled crops.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import cv2

from material_classifier.segmentation import segment_objects
from material_classifier.features import extract_features, RegionFeatures
from material_classifier import synthetic_images as si
from material_classifier.training_data import TRAINING_CROPS

MATERIAL_LABELS = ("plastic", "metal", "glass", "paper_cardboard")
FEATURE_NAMES = (
    "mean_hue", "mean_saturation", "mean_value", "value_std", "saturation_std",
    "edge_density", "specular_ratio", "dark_ratio", "aspect_ratio",
    "circularity", "solidity", "extent",
)
REAL_WEIGHT_MULTIPLIER = 12.0
N_SYNTHETIC_SEEDS = 60
N_HUE_SEEDS = 10
PLASTIC_HUE_VARIANTS = {
    "red": (50, 50, 200), "blue": (200, 50, 50), "green": (50, 160, 50),
    "yellow": (40, 210, 220), "orange": (30, 120, 230), "purple": (160, 50, 140),
    "white": (235, 235, 235), "black": (25, 25, 25),
}


def _feat_vec(f: RegionFeatures):
    return [getattr(f, name) for name in FEATURE_NAMES]


def _load_real_samples():
    samples = []
    for rel_path, bbox, label in TRAINING_CROPS:
        img = cv2.imread(str(REPO_ROOT / rel_path))
        if img is None:
            print(f"  WARNING: could not read {rel_path}, skipping")
            continue
        x1, y1, x2, y2 = bbox
        crop = img[y1:y2, x1:x2]
        regions = segment_objects(crop, min_area_px=120, max_area_fraction=0.98, border_fraction=0.03)
        mask = None
        if regions:
            best = max(regions, key=lambda r: int(np.count_nonzero(r.mask)))
            if np.count_nonzero(best.mask) >= 0.1 * crop.shape[0] * crop.shape[1]:
                mask = best.mask
        if mask is None:
            # Segmentation found nothing usable (common for pale/
            # transparent objects, or crops with no visible background at
            # all, e.g. input2.jpg) -- fall back to treating the whole
            # crop as the object.
            mask = np.full(crop.shape[:2], 255, dtype=np.uint8)
        f = extract_features(crop, mask)
        samples.append((_feat_vec(f), label, True))
    return samples


def _load_synthetic_samples():
    samples = []
    for seed in range(N_SYNTHETIC_SEEDS):
        for label, gen in si.GENERATORS.items():
            img, mask = gen(seed=seed)
            f = extract_features(img, mask)
            samples.append((_feat_vec(f), label, False))
    for bgr in PLASTIC_HUE_VARIANTS.values():
        for seed in range(N_HUE_SEEDS):
            img, mask = si.make_plastic_bottle_image(seed=seed, color_bgr=bgr)
            f = extract_features(img, mask)
            samples.append((_feat_vec(f), "plastic", False))
    return samples


def _softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def train():
    print("Loading real-world training crops...")
    real = _load_real_samples()
    print(f"  {len(real)} real samples from {len(TRAINING_CROPS)} labeled crops")

    print("Generating synthetic calibration samples...")
    synth = _load_synthetic_samples()
    print(f"  {len(synth)} synthetic samples")

    all_samples = real + synth
    label_to_idx = {label: i for i, label in enumerate(MATERIAL_LABELS)}
    X = np.array([s[0] for s in all_samples], dtype=np.float64)
    y = np.array([label_to_idx[s[1]] for s in all_samples])
    is_real = np.array([s[2] for s in all_samples])
    N, D = X.shape
    K = len(MATERIAL_LABELS)

    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma < 1e-6] = 1.0
    Xs = (X - mu) / sigma

    counts = np.bincount(y, minlength=K)
    class_weight = counts.sum() / (K * counts)
    sample_w = class_weight[y] * np.where(is_real, REAL_WEIGHT_MULTIPLIER, 1.0)

    rng = np.random.default_rng(0)
    W = rng.normal(0, 0.01, size=(D, K))
    b = np.zeros(K)
    Y_onehot = np.eye(K)[y]

    lr, l2, n_iter = 0.2, 0.01, 4000
    for it in range(n_iter):
        P = _softmax(Xs @ W + b)
        err = (P - Y_onehot) * sample_w[:, None]
        W -= lr * (Xs.T @ err / N + l2 * W)
        b -= lr * (err.sum(axis=0) / N)

    P = _softmax(Xs @ W + b)
    pred = P.argmax(axis=1)
    print(f"\nOverall training accuracy: {(pred == y).mean():.4f}")
    for k, label in enumerate(MATERIAL_LABELS):
        m = y == k
        print(f"  {label:16s} n={m.sum():4d}  recall={(pred[m] == y[m]).mean():.3f}")

    real_mask = is_real
    real_acc = (pred[real_mask] == y[real_mask]).mean()
    print(f"\nReal-photo crop accuracy: {real_acc:.4f} ({real_mask.sum()} samples)")

    return W, b, mu, sigma


def write_weights_module(W, b, mu, sigma, out_path: Path):
    def arr(a):
        return "np.array([" + ", ".join(f"{v:.6f}" for v in a) + "])"

    def mat(m):
        rows = ",\n    ".join("[" + ", ".join(f"{v:.6f}" for v in row) + "]" for row in m)
        return f"np.array([\n    {rows},\n])"

    content = f'''"""
AUTO-GENERATED by train_classifier.py -- do not hand-edit.

Multinomial logistic regression weights fit over {len(TRAINING_CROPS)} labeled
real-world crops (training_data.py) plus synthetic calibration fixtures
(synthetic_images.py). Rerun `python material_classifier/train_classifier.py`
to regenerate after adding more labeled crops.
"""

import numpy as np

FEATURE_NAMES = {FEATURE_NAMES!r}
MATERIAL_LABELS = {MATERIAL_LABELS!r}

# Standardization applied to raw features before scoring (z-score).
FEATURE_MEAN = {arr(mu)}
FEATURE_STD = {arr(sigma)}

# Linear scoring weights: raw_scores = standardized_features @ WEIGHTS + BIAS
# shape (12 features, 4 classes), columns ordered as MATERIAL_LABELS.
WEIGHTS = {mat(W)}
BIAS = {arr(b)}
'''
    out_path.write_text(content)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    W, b, mu, sigma = train()
    write_weights_module(W, b, mu, sigma, REPO_ROOT / "material_classifier" / "trained_weights.py")
