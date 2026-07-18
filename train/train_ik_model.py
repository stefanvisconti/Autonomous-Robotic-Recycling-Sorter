#!/usr/bin/env python3
"""
Train the neural-network inverse-kinematics model described in Section 5.7
of the report. This script has no hardware or GPU dependencies — it uses
forward kinematics to synthesize training data, then fits a small MLP with
scikit-learn.

Usage:
    python train/train_ik_model.py --samples 20000 --hidden 100 --out weights/ik_neural_net.pkl
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from config.settings import DEFAULT_CONFIG
from planning.ik_neural_net import NeuralIKModel, generate_training_data
from planning.kinematics import JointAngles, forward_kinematics


def evaluate(model: NeuralIKModel, X_test: np.ndarray, arm) -> dict:
    """
    Evaluate the trained model by round-tripping: predict joint angles for
    each test target, run forward kinematics on the prediction, and measure
    the resulting end-effector position error. This mirrors the evaluation
    method used in Section 6.6.1 of the report (Figures 46-49).
    """
    errors = []
    for x, y, orientation in X_test:
        pred_joints = model.predict(x, y, orientation)
        pred_x, pred_y = forward_kinematics(pred_joints, arm)
        error = np.hypot(pred_x - x, pred_y - y)
        errors.append(error)
    errors = np.array(errors)
    max_reach = sum(arm.link_lengths_cm)
    return {
        "mean_error_cm": float(errors.mean()),
        "max_error_cm": float(errors.max()),
        "mean_error_pct_of_reach": float(errors.mean() / max_reach * 100),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=20000, help="Number of training samples to synthesize")
    parser.add_argument("--test-samples", type=int, default=2000, help="Number of held-out test samples")
    parser.add_argument("--hidden", type=int, default=100, help="Hidden layer size")
    parser.add_argument("--activation", type=str, default="tanh", choices=["tanh", "relu", "logistic"])
    parser.add_argument("--out", type=str, default="weights/ik_neural_net.pkl")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    arm = DEFAULT_CONFIG.arm

    print(f"Generating {args.samples} training samples via forward kinematics...")
    X_train, Y_train = generate_training_data(args.samples, arm, seed=args.seed)

    print(f"Generating {args.test_samples} held-out test samples...")
    X_test, _ = generate_training_data(args.test_samples, arm, seed=args.seed + 1)

    print(f"Training MLP (hidden_layer_sizes=({args.hidden},), activation='{args.activation}')...")
    model = NeuralIKModel(hidden_layer_sizes=(args.hidden,), activation=args.activation)
    model.fit(X_train, Y_train)

    print("Evaluating on held-out targets...")
    metrics = evaluate(model, X_test, arm)
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    model.save(args.out)
    print(f"Saved trained model to {args.out}")


if __name__ == "__main__":
    main()
