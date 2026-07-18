#!/usr/bin/env python3
"""
Standalone command-line program: feed it an image file, get back every
object it detected, classified as plastic / metal / glass / paper_cardboard,
with a confidence score for each.

Usage:
    python classify_image_cli.py --image photo.jpg
    python classify_image_cli.py --image photo.jpg --output annotated.png
    python classify_image_cli.py --image photo.jpg --json results.json
    python classify_image_cli.py --image photo.jpg --backend yolo --weights weights/material_yolo.pt

Two backends:
  --backend classical (default): the color/texture/shape heuristic
    classifier in classifier.py. Needs no trained weights and no network
    access — this is what actually runs today.
  --backend yolo: a YOLO model fine-tuned on the four material classes
    (yolo_backend.py). Requires `ultralytics` and a trained checkpoint;
    this is the intended production path once that checkpoint exists.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from material_classifier.pipeline import classify_image, DetectedObject
from material_classifier.visualize import draw_detections


def _detections_to_dicts(detections):
    return [
        {
            "bbox": list(det.bbox),
            "label": det.label,
            "confidence": round(det.confidence, 4),
            "scores": {k: round(v, 4) for k, v in det.scores.items()},
            "pixel_count": det.pixel_count,
        }
        for det in detections
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=str, required=True, help="Path to the input image file.")
    parser.add_argument("--output", type=str, default=None,
                         help="If given, save an annotated copy of the image (boxes + labels + confidence) here.")
    parser.add_argument("--json", type=str, default=None,
                         help="If given, write detection results as JSON to this path.")
    parser.add_argument("--min-area", type=int, default=400,
                         help="Minimum region size (pixels) to be considered a real object, not noise.")
    parser.add_argument("--min-confidence", type=float, default=0.0,
                         help="Drop detections whose winning-class confidence is below this (0-1).")
    parser.add_argument("--backend", choices=["classical", "yolo"], default="classical",
                         help="Which classification backend to use (see module docstring above).")
    parser.add_argument("--weights", type=str, default=None,
                         help="Path to a fine-tuned checkpoint; required when --backend yolo is used.")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"ERROR: image not found: {image_path}", file=sys.stderr)
        return 1

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        print(f"ERROR: could not read image (unsupported format?): {image_path}", file=sys.stderr)
        return 1

    if args.backend == "classical":
        detections = classify_image(image_bgr, min_area_px=args.min_area, min_confidence=args.min_confidence)
    else:
        if not args.weights:
            print("ERROR: --backend yolo requires --weights <path to checkpoint>.", file=sys.stderr)
            return 1
        from material_classifier.yolo_backend import YoloMaterialClassifier
        model = YoloMaterialClassifier(args.weights)
        detections = model.detect(image_bgr)
        if args.min_confidence > 0:
            detections = [d for d in detections if d.confidence >= args.min_confidence]

    print(f"Found {len(detections)} object(s) in {image_path.name}:\n")
    for i, det in enumerate(detections):
        print(f"  [{i}] {det.label:16s} confidence={det.confidence * 100:5.1f}%  bbox={det.bbox}")
        score_str = "  ".join(f"{k}={v * 100:4.1f}%" for k, v in det.scores.items())
        print(f"       ({score_str})")

    if args.output:
        annotated = draw_detections(image_bgr, detections)
        cv2.imwrite(args.output, annotated)
        print(f"\nSaved annotated image to {args.output}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(_detections_to_dicts(detections), f, indent=2)
        print(f"Saved detection results to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
