"""Prescribed nonlinear feature maps for the XOR and circles datasets."""

from __future__ import annotations

import numpy as np


def transform(dataset: str, X: np.ndarray) -> np.ndarray:
    """Apply the assignment's handcrafted map to raw two-dimensional inputs."""
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError(f"Expected input with shape (n, 2), received {X.shape}")
    if dataset == "xor":
        return np.column_stack((X[:, 0], X[:, 1], X[:, 0] * X[:, 1]))
    if dataset == "circles":
        squared_radius = np.sum(X**2, axis=1)
        return np.column_stack((X[:, 0], X[:, 1], squared_radius))
    raise ValueError(f"No prescribed nonlinear feature map for {dataset!r}")
