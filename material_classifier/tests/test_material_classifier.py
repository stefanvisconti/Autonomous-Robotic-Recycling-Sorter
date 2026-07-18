import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest

from material_classifier.synthetic_images import generate_all, make_plastic_bottle_image
from material_classifier.features import extract_features
from material_classifier.classifier import classify_region, MATERIAL_LABELS
from material_classifier.segmentation import segment_objects
from material_classifier.pipeline import classify_image


# ---------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------

def test_extract_features_returns_values_in_expected_ranges():
    images = generate_all(seed=0)
    for label, (img, mask) in images.items():
        f = extract_features(img, mask)
        assert 0.0 <= f.mean_hue <= 1.0
        assert 0.0 <= f.mean_saturation <= 1.0
        assert 0.0 <= f.mean_value <= 1.0
        assert 0.0 <= f.edge_density <= 1.0
        assert 0.0 <= f.specular_ratio <= 1.0
        assert 0.0 <= f.dark_ratio <= 1.0
        assert 0.0 <= f.circularity <= 1.0
        assert 0.0 <= f.solidity <= 1.0
        assert 0.0 <= f.extent <= 1.0
        assert f.aspect_ratio >= 1.0
        assert f.pixel_count > 0


def test_extract_features_rejects_empty_mask():
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    mask = np.zeros((50, 50), dtype=np.uint8)  # nothing selected
    with pytest.raises(ValueError):
        extract_features(img, mask)


def test_glass_jar_has_high_brightness_variance():
    """The defining glass signature: a bright specular highlight AND a
    dark refracted band in the same object (see classifier.py docstring).
    """
    img, mask = generate_all(seed=0)["glass"]
    f = extract_features(img, mask)
    assert f.value_std > 0.15
    assert f.dark_ratio > 0.05


def test_cardboard_has_high_edge_density():
    """The defining paper/cardboard signature: fibrous/corrugated texture
    produces many more internal edges than a smooth molded surface."""
    img, mask = generate_all(seed=0)["paper_cardboard"]
    f = extract_features(img, mask)
    assert f.edge_density > 0.1


# ---------------------------------------------------------------------
# Classifier accuracy (against synthetic ground truth)
# ---------------------------------------------------------------------

def test_classifier_gets_all_four_classes_right_on_default_seed():
    images = generate_all(seed=0)
    for true_label, (img, mask) in images.items():
        f = extract_features(img, mask)
        result = classify_region(f)
        assert result.label == true_label, f"expected {true_label}, got {result.label}"


def test_classifier_scores_sum_to_one():
    img, mask = generate_all(seed=0)["metal"]
    f = extract_features(img, mask)
    result = classify_region(f)
    assert sum(result.scores.values()) == pytest.approx(1.0, abs=1e-6)
    assert set(result.scores.keys()) == set(MATERIAL_LABELS)


def test_classifier_accuracy_across_many_seeds():
    """Broader robustness check than the single-seed test above — the
    classifier should generalize across the noise/randomization built
    into synthetic_images.py, not just happen to work for seed 0."""
    total, correct = 0, 0
    for seed in range(15):
        images = generate_all(seed=seed)
        for true_label, (img, mask) in images.items():
            f = extract_features(img, mask)
            result = classify_region(f)
            total += 1
            correct += int(result.label == true_label)
    accuracy = correct / total
    assert accuracy >= 0.95, f"accuracy {accuracy:.2%} across {total} synthetic samples"


def test_classifier_handles_colored_plastics():
    """Plastic's defining feature (high saturation) should hold regardless
    of which specific color the object is dyed."""
    for color in [(200, 80, 40), (60, 180, 70), (40, 210, 230)]:  # blue, green, yellow (BGR)
        img, mask = make_plastic_bottle_image(color_bgr=color, seed=1)
        f = extract_features(img, mask)
        result = classify_region(f)
        assert result.label == "plastic", f"color={color} misclassified as {result.label}"


# ---------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------

def _compose_grid(seed=2, tile=400):
    images = generate_all(seed=seed)
    canvas = np.full((tile * 2, tile * 2, 3), 235, dtype=np.uint8)
    positions = {"metal": (0, 0), "glass": (tile, 0), "plastic": (0, tile), "paper_cardboard": (tile, tile)}
    for label, (img, mask) in images.items():
        x, y = positions[label]
        region = canvas[y:y + tile, x:x + tile]
        region[mask > 0] = img[mask > 0]
    return canvas, positions, tile


def test_segmentation_finds_one_region_per_object():
    canvas, positions, tile = _compose_grid()
    regions = segment_objects(canvas)
    assert len(regions) == 4


def test_segmentation_regions_land_in_expected_grid_cells():
    canvas, positions, tile = _compose_grid()
    regions = segment_objects(canvas)

    found_labels = set()
    for region in regions:
        cx = (region.bbox[0] + region.bbox[2]) // 2
        cy = (region.bbox[1] + region.bbox[3]) // 2
        for label, (x, y) in positions.items():
            if x <= cx < x + tile and y <= cy < y + tile:
                found_labels.add(label)
    assert found_labels == set(positions.keys())


def test_segmentation_ignores_small_noise():
    canvas = np.full((200, 200, 3), 235, dtype=np.uint8)
    canvas[50:52, 50:52] = (10, 10, 10)  # a 2x2 speck, well under default min_area
    regions = segment_objects(canvas, min_area_px=400)
    assert len(regions) == 0


# ---------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------

def test_classify_image_end_to_end_multi_object():
    canvas, positions, tile = _compose_grid(seed=3)
    detections = classify_image(canvas)
    assert len(detections) == 4

    labels_found = {det.label for det in detections}
    assert labels_found == set(positions.keys())
    for det in detections:
        assert 0.0 <= det.confidence <= 1.0
        assert len(det.bbox) == 4
        assert sum(det.scores.values()) == pytest.approx(1.0, abs=1e-6)


def test_classify_image_min_confidence_filters_results():
    canvas, _, _ = _compose_grid(seed=4)
    all_detections = classify_image(canvas, min_confidence=0.0)
    strict_detections = classify_image(canvas, min_confidence=0.99)
    assert len(strict_detections) <= len(all_detections)


def test_classify_image_on_blank_image_finds_nothing():
    blank = np.full((200, 200, 3), 235, dtype=np.uint8)
    detections = classify_image(blank)
    assert detections == []
