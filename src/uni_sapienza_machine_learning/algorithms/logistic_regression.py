"""NumPy implementation of binary logistic regression."""

from __future__ import annotations

import time

import numpy as np


def sigmoid(scores: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    probabilities = np.empty_like(scores)
    positive = scores >= 0
    probabilities[positive] = 1.0 / (1.0 + np.exp(-scores[positive]))
    exp_scores = np.exp(scores[~positive])
    probabilities[~positive] = exp_scores / (1.0 + exp_scores)
    return probabilities


def cross_entropy(y: np.ndarray, probabilities: np.ndarray) -> float:
    """Mean binary cross-entropy using natural logarithms."""
    epsilon = np.finfo(float).eps
    clipped = np.clip(probabilities, epsilon, 1.0 - epsilon)
    return float(-np.mean(y * np.log(clipped) + (1.0 - y) * np.log1p(-clipped)))


def metrics(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    bias: float,
    penalty: float,
) -> dict[str, float]:
    """Return classification error, unregularized loss, and regularized objective."""
    probabilities = sigmoid(X @ weights + bias)
    predictions = probabilities >= 0.5
    error = float(np.mean(predictions != y.astype(bool)))
    loss = cross_entropy(y, probabilities)
    return {
        "error": error,
        "cross_entropy": loss,
        "objective": loss + penalty * float(weights @ weights),
    }


def train_candidate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    penalty: float,
    *,
    learning_rate: float,
    updates: int,
    log_every: int,
) -> tuple[np.ndarray, float, list[dict[str, float]], float]:
    """Train from zero initialization using full-batch gradient descent."""
    weights = np.zeros(X_train.shape[1], dtype=float)
    bias = 0.0
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    def record(update: int) -> None:
        train = metrics(X_train, y_train, weights, bias, penalty)
        validation = metrics(X_val, y_val, weights, bias, penalty)
        history.append(
            {
                "update": update,
                "train_error": train["error"],
                "validation_error": validation["error"],
                "train_cross_entropy": train["cross_entropy"],
                "validation_cross_entropy": validation["cross_entropy"],
                "train_objective": train["objective"],
            }
        )

    record(0)
    for update in range(1, updates + 1):
        probabilities = sigmoid(X_train @ weights + bias)
        residual = probabilities - y_train
        weight_gradient = (X_train.T @ residual) / len(
            y_train
        ) + 2.0 * penalty * weights
        bias_gradient = float(np.mean(residual))
        if not np.isfinite(weight_gradient).all() or not np.isfinite(bias_gradient):
            raise FloatingPointError(f"nonfinite gradient at update {update}")
        weights -= learning_rate * weight_gradient
        bias -= learning_rate * bias_gradient
        if update % log_every == 0:
            record(update)
        if not np.isfinite(weights).all() or not np.isfinite(bias):
            raise FloatingPointError(f"nonfinite parameters at update {update}")

    elapsed = time.perf_counter() - started
    return weights, bias, history, elapsed
