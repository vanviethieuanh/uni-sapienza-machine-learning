"""Linear soft-margin SVM baseline backed by scikit-learn."""

from __future__ import annotations

import time

import numpy as np
from sklearn.svm import SVC


def fit_candidate(
    X_train: np.ndarray, y_train: np.ndarray, C: float
) -> tuple[SVC, float]:
    """Fit a deterministic linear SVC and return the model and fit time."""
    model = SVC(kernel="linear", C=C)
    started = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - started
    return model, elapsed


def classification_error(model: SVC, X: np.ndarray, y: np.ndarray) -> float:
    """Compute classification error from the SVC's hard predictions."""
    return float(np.mean(model.predict(X) != y))
