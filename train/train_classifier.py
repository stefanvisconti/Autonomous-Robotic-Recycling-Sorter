#!/usr/bin/env python3
"""
Fine-tune a YOLO detector on the combined recyclables dataset described in
Section 5.1 of the report (TACO + ZeroWaste + a manually labeled set of the
five target classes, remapped to config.settings.MaterialClass).

This script assumes the dataset has already been converted to YOLO format
(images/ + labels/ directories with a data.yaml describing the class
names) via the companion script train/prepare_dataset.py. It is a thin
wrapper around the `ultralytics` CLI/API and is not runnable in an
environment without `ultralytics` and a GPU (or patience); see README.md
for setup notes.

Usage:
    python train/train_classifier.py --data data/recyclables.yaml --epochs 100
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, required=True, help="Path to YOLO-format data.yaml")
    parser.add_argument("--model", type=str, default="yolov8m.pt", help="Base checkpoint to fine-tune from")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--out", type=str, default="weights/yolo_recycling.pt")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "This script requires the 'ultralytics' package: pip install ultralytics"
        ) from exc

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        # Recyclables are prone to being crushed/deformed, so a higher
        # degree of scale/shear augmentation than YOLO's defaults helps
        # generalization (see the deformation discussion in Section 5.2).
        degrees=10.0,
        shear=5.0,
        scale=0.5,
        mixup=0.1,
    )

    # Export the best checkpoint to the path expected by
    # config.settings.DetectionConfig.model_weights.
    best_ckpt = model.trainer.best
    import shutil
    shutil.copy(best_ckpt, args.out)
    print(f"Best checkpoint copied to {args.out}")


if __name__ == "__main__":
    main()
