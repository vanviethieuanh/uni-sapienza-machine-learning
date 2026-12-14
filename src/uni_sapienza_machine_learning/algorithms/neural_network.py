"""NumPy implementation of a one-hidden-layer ReLU classifier."""

from __future__ import annotations

import time

import numpy as np

from .logistic_regression import cross_entropy, sigmoid

Parameters = dict[str, np.ndarray]


def initialize_parameters(input_dim: int, hidden_width: int, seed: int) -> Parameters:
    """Initialize a fresh network using the assignment's prescribed scales."""
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0.0, 2.0 / input_dim, size=(hidden_width, input_dim)),
        "b1": np.zeros(hidden_width, dtype=float),
        "W2": rng.normal(0.0, 1.0 / hidden_width, size=(1, hidden_width)),
        "b2": np.zeros(1, dtype=float),
    }


def _forward(
    X: np.ndarray, parameters: Parameters
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hidden_pre_activation = X @ parameters["W1"].T + parameters["b1"]
    hidden = np.maximum(hidden_pre_activation, 0.0)
    scores = (hidden @ parameters["W2"].T + parameters["b2"]).reshape(-1)
    return sigmoid(scores), hidden_pre_activation, hidden


def predict_proba(X: np.ndarray, parameters: Parameters) -> np.ndarray:
    """Return positive-class probabilities for a batch of examples."""
    probabilities, _, _ = _forward(X, parameters)
    return probabilities


def metrics(
    X: np.ndarray,
    y: np.ndarray,
    parameters: Parameters,
    penalty: float,
) -> dict[str, float]:
    probabilities = predict_proba(X, parameters)
    error = float(np.mean((probabilities >= 0.5) != y.astype(bool)))
    loss = cross_entropy(y, probabilities)
    squared_weights = float(
        np.sum(parameters["W1"] ** 2) + np.sum(parameters["W2"] ** 2)
    )
    return {
        "error": error,
        "cross_entropy": loss,
        "objective": loss + penalty * squared_weights,
    }


def loss_and_gradients(
    X: np.ndarray,
    y: np.ndarray,
    parameters: Parameters,
    penalty: float,
) -> tuple[float, Parameters]:
    """Calculate the regularized BCE and all weight/bias gradients."""
    probabilities, hidden_pre_activation, hidden = _forward(X, parameters)
    loss = cross_entropy(y, probabilities)
    squared_weights = float(
        np.sum(parameters["W1"] ** 2) + np.sum(parameters["W2"] ** 2)
    )
    objective = loss + penalty * squared_weights

    output_delta = (probabilities - y) / len(y)
    grad_W2 = (output_delta @ hidden).reshape(parameters["W2"].shape)
    grad_W2 += 2.0 * penalty * parameters["W2"]
    grad_b2 = np.array([np.sum(output_delta)], dtype=float)

    hidden_delta = (output_delta[:, None] @ parameters["W2"]) * (
        hidden_pre_activation > 0.0
    )
    grad_W1 = hidden_delta.T @ X
    grad_W1 += 2.0 * penalty * parameters["W1"]
    grad_b1 = np.sum(hidden_delta, axis=0)

    gradients = {"W1": grad_W1, "b1": grad_b1, "W2": grad_W2, "b2": grad_b2}
    for name, parameter in parameters.items():
        if gradients[name].shape != parameter.shape:
            raise ValueError(
                f"Gradient {name} has shape {gradients[name].shape}; expected {parameter.shape}"
            )
    return float(objective), gradients


def check_implementation(X: np.ndarray, y: np.ndarray) -> None:
    """Check vectorized predictions against single-example evaluation and gradient shapes."""
    sample_X = X[:5]
    sample_y = y[:5]
    parameters = initialize_parameters(X.shape[1], hidden_width=2, seed=0)
    batch_predictions = predict_proba(sample_X, parameters)
    individual_predictions = np.array(
        [
            predict_proba(sample_X[i : i + 1], parameters)[0]
            for i in range(len(sample_X))
        ]
    )
    if not np.allclose(batch_predictions, individual_predictions):
        raise AssertionError(
            "Vectorized network predictions differ from individual predictions"
        )
    _, gradients = loss_and_gradients(sample_X, sample_y, parameters, penalty=0.0)
    for name, parameter in parameters.items():
        if gradients[name].shape != parameter.shape:
            raise AssertionError(f"Gradient shape check failed for {name}")


def train_candidate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden_width: int,
    penalty: float,
    seed: int,
    learning_rate: float,
    updates: int,
    log_every: int,
) -> tuple[Parameters, list[dict[str, float]], float, str | None]:
    """Run full-batch gradient descent; return last valid parameters and diagnostics."""
    parameters = initialize_parameters(X_train.shape[1], hidden_width, seed)
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    def record(update: int) -> None:
        train = metrics(X_train, y_train, parameters, penalty)
        validation = metrics(X_val, y_val, parameters, penalty)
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
    last_valid_update = 0
    failure: str | None = None
    for update in range(1, updates + 1):
        objective, gradients = loss_and_gradients(X_train, y_train, parameters, penalty)
        if not np.isfinite(objective):
            failure = f"nonfinite loss at update {update}"
            break
        if any(not np.isfinite(gradient).all() for gradient in gradients.values()):
            failure = f"nonfinite gradient at update {update}"
            break
        updated_parameters = {
            name: parameter - learning_rate * gradients[name]
            for name, parameter in parameters.items()
        }
        if any(
            not np.isfinite(parameter).all()
            for parameter in updated_parameters.values()
        ):
            failure = f"nonfinite parameters at update {update}"
            break
        parameters = updated_parameters
        last_valid_update = update
        if update % log_every == 0:
            record(update)

    if failure is not None and history[-1]["update"] != last_valid_update:
        record(last_valid_update)
    elapsed = time.perf_counter() - started
    return parameters, history, elapsed, failure
