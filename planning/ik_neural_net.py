"""
Neural-network inverse-kinematics model, following the approach of Duka
(2014) referenced in Section 5.7 of the report: train a feedforward network
to approximate the inverse-kinematics mapping by first generating training
data with *forward* kinematics (which is unambiguous), then training the
network to invert that mapping.

In this design the network is not used to directly command the arm.
Instead, its output serves as an initial guess fed to the numerical
Levenberg-Marquardt solver (planning/ik_numerical.py), which then refines
it to an exact solution — see planning/motion_planner.py for the combined
hierarchy, matching Figure 54 of the original report.

Implemented as a small single-hidden-layer MLP in plain NumPy, trained with
a from-scratch Adam optimizer, rather than with scikit-learn's MLPRegressor.
This is a deliberate choice, not just a style preference: scikit-learn pulls
in pandas as a transitive dependency, and pandas' compiled extensions being
built against a different numpy ABI than the one currently installed is a
common source of environment breakage (`ValueError: numpy.dtype size
changed, may indicate binary incompatibility`), particularly in conda
environments that have been partially upgraded. Since this network is only
three inputs and three outputs with a single small hidden layer, a
dependency-free implementation trains in well under a second on a laptop
CPU and removes that failure mode entirely rather than merely deferring it.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from config.settings import ArmConfig, DEFAULT_CONFIG
from planning.kinematics import JointAngles, forward_kinematics, end_effector_orientation, random_reachable_pose


def generate_training_data(
    n_samples: int,
    arm: ArmConfig = DEFAULT_CONFIG.arm,
    seed: int = 0,
):
    """
    Synthesize (end-effector pose -> joint angles) training pairs by
    sampling random reachable joint configurations and computing their
    forward kinematics, following Duka's data-generation approach.

    Returns
    -------
    X : np.ndarray, shape (n_samples, 3)  — (x, y, orientation)
    Y : np.ndarray, shape (n_samples, 3)  — (theta1, theta2, theta3)
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, 3))
    Y = np.zeros((n_samples, 3))

    for i in range(n_samples):
        joints = random_reachable_pose(arm, rng)
        x, y = forward_kinematics(joints, arm)
        orientation = end_effector_orientation(joints)
        X[i] = [x, y, orientation]
        Y[i] = joints.as_array()

    return X, Y


class _StandardScaler:
    """Minimal zero-mean/unit-variance feature scaler (NumPy-only
    replacement for sklearn.preprocessing.StandardScaler)."""

    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X: np.ndarray) -> "_StandardScaler":
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        # Avoid division by zero for a constant feature.
        self.scale_ = np.where(std < 1e-12, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        return X * self.scale_ + self.mean_


def _activation(z: np.ndarray, kind: str) -> np.ndarray:
    if kind == "tanh":
        return np.tanh(z)
    if kind == "relu":
        return np.maximum(0.0, z)
    if kind == "logistic":
        return 1.0 / (1.0 + np.exp(-z))
    raise ValueError(f"Unknown activation '{kind}'. Expected 'tanh', 'relu', or 'logistic'.")


def _activation_grad(a: np.ndarray, z: np.ndarray, kind: str) -> np.ndarray:
    """Derivative of the activation function, expressed in terms of the
    activation's own output `a` where convenient (cheaper than recomputing
    from `z`)."""
    if kind == "tanh":
        return 1.0 - a ** 2
    if kind == "relu":
        return (z > 0.0).astype(z.dtype)
    if kind == "logistic":
        return a * (1.0 - a)
    raise ValueError(f"Unknown activation '{kind}'. Expected 'tanh', 'relu', or 'logistic'.")


class _SimpleMLP:
    """
    A single-hidden-layer feedforward network with a linear output layer,
    trained by full-batch gradient descent on mean-squared error using the
    Adam update rule. This is the entire "deep learning framework" this
    project needs: three inputs, one hidden layer, three outputs.
    """

    def __init__(self, n_inputs: int, n_hidden: int, n_outputs: int, activation: str = "tanh", seed: int = 0):
        self.activation = activation
        rng = np.random.default_rng(seed)
        # Xavier/Glorot-uniform initialization.
        limit1 = np.sqrt(6.0 / (n_inputs + n_hidden))
        limit2 = np.sqrt(6.0 / (n_hidden + n_outputs))
        self.W1 = rng.uniform(-limit1, limit1, size=(n_inputs, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.uniform(-limit2, limit2, size=(n_hidden, n_outputs))
        self.b2 = np.zeros(n_outputs)

    def _forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = X @ self.W1 + self.b1
        a1 = _activation(z1, self.activation)
        z2 = a1 @ self.W2 + self.b2
        return z2, a1, z1

    def predict(self, X: np.ndarray) -> np.ndarray:
        out, _, _ = self._forward(X)
        return out

    def fit(self, X: np.ndarray, Y: np.ndarray, epochs: int = 2000, lr: float = 0.01) -> None:
        n = X.shape[0]
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for t in range(1, epochs + 1):
            z2, a1, z1 = self._forward(X)

            # Gradient of mean-squared error w.r.t. each parameter.
            error = z2 - Y  # (n, n_outputs)
            dW2 = a1.T @ error / n
            db2 = error.mean(axis=0)
            dz1 = (error @ self.W2.T) * _activation_grad(a1, z1, self.activation)
            dW1 = X.T @ dz1 / n
            db1 = dz1.mean(axis=0)
            grads = [dW1, db1, dW2, db2]

            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g ** 2)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)


class NeuralIKModel:
    """
    Wraps a small NumPy MLP plus input/output scalers so that (x, y,
    orientation) queries in centimeters/radians can be used directly
    without the caller needing to manage normalization.
    """

    def __init__(self, hidden_layer_sizes=(100,), activation: str = "tanh"):
        if len(hidden_layer_sizes) != 1:
            raise ValueError(
                "NeuralIKModel currently supports exactly one hidden layer; "
                f"got hidden_layer_sizes={hidden_layer_sizes!r}."
            )
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.model = _SimpleMLP(
            n_inputs=3,
            n_hidden=hidden_layer_sizes[0],
            n_outputs=3,
            activation=activation,
        )
        self.x_scaler = _StandardScaler()
        self.y_scaler = _StandardScaler()
        self._is_fitted = False

    def fit(self, X: np.ndarray, Y: np.ndarray, epochs: int = 2000, lr: float = 0.01) -> None:
        X_scaled = self.x_scaler.fit_transform(X)
        Y_scaled = self.y_scaler.fit_transform(Y)
        self.model.fit(X_scaled, Y_scaled, epochs=epochs, lr=lr)
        self._is_fitted = True

    def predict(self, x: float, y: float, orientation: float = 0.0) -> JointAngles:
        if not self._is_fitted:
            raise RuntimeError("NeuralIKModel.fit() must be called before predict().")
        query = np.array([[x, y, orientation]])
        query_scaled = self.x_scaler.transform(query)
        pred_scaled = self.model.predict(query_scaled)
        pred = self.y_scaler.inverse_transform(pred_scaled)[0]
        return JointAngles.from_array(pred)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "NeuralIKModel":
        with open(path, "rb") as f:
            return pickle.load(f)


def train_default_model(
    n_samples: int = 20000,
    arm: ArmConfig = DEFAULT_CONFIG.arm,
    save_path: Optional[str] = "weights/ik_neural_net.pkl",
) -> NeuralIKModel:
    """
    Convenience entry point matching the workflow described in Section
    5.7: generate synthetic forward-kinematics training data, fit the
    network, and optionally persist it to disk for reuse by
    planning/motion_planner.py.
    """
    X, Y = generate_training_data(n_samples, arm)
    model = NeuralIKModel()
    model.fit(X, Y)
    if save_path:
        model.save(save_path)
    return model
