"""Train logistic-regression candidates and render a comparison grid."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import ListedColormap

from .algorithms import linear_svm, logistic_regression
from .load_data import EXPECTED, load_archive

REQUIRED_LAMBDAS = (0.0, 1e-3, 1e-2)
LAMBDAS = (*REQUIRED_LAMBDAS, 1e-1)
LEARNING_RATE = 0.1
UPDATES = 1000
LOG_EVERY = 10
DATASETS = ("linear.npz", "xor.npz", "circles.npz")
SVM_C_VALUES = (0.1, 1.0, 10.0)


def _format_lambda(value: float) -> str:
    return "0" if value == 0 else f"{value:g}"


def _format_c(value: float) -> str:
    return f"{value:g}"


def _save_figure(fig: plt.Figure, output_path: Path) -> None:
    """Export padded high-resolution PNG and scalable PDF versions."""
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.35)
    fig.savefig(
        output_path.with_suffix(".pdf"),
        format="pdf",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.35,
    )


def _plot_logistic_grid(
    output_path: Path,
    model_runs: dict[str, list[dict[str, object]]],
    raw_data: dict[str, dict[str, np.ndarray]],
    standardizers: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(3, 4, figsize=(21, 18), squeeze=False)
    region_map = ListedColormap(("#dbeafe", "#ffedd5"))
    points = ("#1d4ed8", "#c2410c")

    for row, name in enumerate(DATASETS):
        raw = raw_data[name]
        X_train, y_train = raw["X_train"], raw["y_train"]
        mean, scale = standardizers[name]
        x_padding = max(float(np.ptp(X_train[:, 0])) * 0.07, 0.1)
        y_padding = max(float(np.ptp(X_train[:, 1])) * 0.07, 0.1)
        x_limits = (
            float(X_train[:, 0].min() - x_padding),
            float(X_train[:, 0].max() + x_padding),
        )
        y_limits = (
            float(X_train[:, 1].min() - y_padding),
            float(X_train[:, 1].max() + y_padding),
        )
        xx, yy = np.meshgrid(np.linspace(*x_limits, 220), np.linspace(*y_limits, 220))
        grid_raw = np.column_stack((xx.ravel(), yy.ravel()))
        grid = (grid_raw - mean) / scale

        for column, run in enumerate(model_runs[name]):
            ax = axes[row, column]
            probabilities = logistic_regression.sigmoid(
                grid @ run["weights"] + float(run["bias"])
            )
            regions = (probabilities >= 0.5).astype(int).reshape(xx.shape)
            ax.contourf(
                xx, yy, regions, levels=(-0.5, 0.5, 1.5), cmap=region_map, alpha=0.85
            )
            if probabilities.min() < 0.5 < probabilities.max():
                ax.contour(
                    xx,
                    yy,
                    probabilities.reshape(xx.shape),
                    levels=(0.5,),
                    colors="#111827",
                    linewidths=1.5,
                )
            sns.scatterplot(
                x=X_train[:, 0],
                y=X_train[:, 1],
                hue=y_train,
                hue_order=(0, 1),
                palette={0: points[0], 1: points[1]},
                s=10,
                alpha=0.55,
                linewidth=0,
                legend=False,
                ax=ax,
            )
            lam = float(run["lambda"])
            selected = bool(run["selected"])
            title = f"λ = {_format_lambda(lam)}" + ("  •  selected" if selected else "")
            ax.set_title(title, fontsize=11, weight="bold" if selected else "normal")
            if selected:
                for spine in ax.spines.values():
                    spine.set_edgecolor("#0f766e")
                    spine.set_linewidth(2.2)
            ax.set_xlim(x_limits)
            ax.set_ylim(y_limits)
            ax.set_xlabel("x1")
            ax.set_ylabel("x2")
            train = run["train_metrics"]
            validation = run["validation_metrics"]
            test = run["test_metrics"]
            metric_text = (
                f"E train/val/test: {train['error']:.3f} / {validation['error']:.3f} / "
                + (
                    f"{test['error']:.3f}*\nBCE train/val/test: {train['cross_entropy']:.4f} / "
                    f"{validation['cross_entropy']:.4f} / {test['cross_entropy']:.4f}*"
                    if selected
                    else f"—\nBCE train/val/test: {train['cross_entropy']:.4f} / "
                    f"{validation['cross_entropy']:.4f} / —"
                )
            )
            ax.text(
                0.5,
                -0.30,
                f"λ={_format_lambda(lam)}"
                + (" (selected)" if selected else "")
                + "\n"
                + metric_text,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8.5,
                color="#1f2937",
                bbox={
                    "boxstyle": "round,pad=0.35",
                    "facecolor": "white",
                    "edgecolor": "#cbd5e1",
                    "alpha": 0.95,
                },
            )
        axes[row, 0].annotate(
            name.removesuffix(".npz").capitalize(),
            xy=(-0.34, 0.5),
            xycoords="axes fraction",
            rotation=90,
            ha="center",
            va="center",
            fontsize=12,
            weight="bold",
        )

    fig.suptitle(
        "Logistic regression: datasets × regularization",
        fontsize=18,
        weight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.965,
        "Metrics are errors (not accuracies); *test values are shown only for the validation-selected λ.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    fig.subplots_adjust(
        left=0.09, right=0.99, top=0.94, bottom=0.09, hspace=0.82, wspace=0.2
    )
    _save_figure(fig, output_path)
    plt.close(fig)


def _plot_svm_grid(
    output_path: Path,
    model_runs: dict[str, list[dict[str, object]]],
    raw_data: dict[str, dict[str, np.ndarray]],
    standardizers: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Plot SVM regions and candidate errors, without probability metrics."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(3, 3, figsize=(17, 15), squeeze=False)
    region_map = ListedColormap(("#dbeafe", "#ffedd5"))
    points = ("#1d4ed8", "#c2410c")

    for row, name in enumerate(DATASETS):
        raw = raw_data[name]
        X_train, y_train = raw["X_train"], raw["y_train"]
        mean, scale = standardizers[name]
        x_padding = max(float(np.ptp(X_train[:, 0])) * 0.07, 0.1)
        y_padding = max(float(np.ptp(X_train[:, 1])) * 0.07, 0.1)
        x_limits = (
            float(X_train[:, 0].min() - x_padding),
            float(X_train[:, 0].max() + x_padding),
        )
        y_limits = (
            float(X_train[:, 1].min() - y_padding),
            float(X_train[:, 1].max() + y_padding),
        )
        xx, yy = np.meshgrid(np.linspace(*x_limits, 220), np.linspace(*y_limits, 220))
        grid_raw = np.column_stack((xx.ravel(), yy.ravel()))
        grid = (grid_raw - mean) / scale

        for column, run in enumerate(model_runs[name]):
            ax = axes[row, column]
            model = run["model"]
            predictions = model.predict(grid)
            regions = predictions.reshape(xx.shape)
            ax.contourf(
                xx, yy, regions, levels=(-0.5, 0.5, 1.5), cmap=region_map, alpha=0.85
            )
            scores = model.decision_function(grid).reshape(xx.shape)
            if scores.min() < 0 < scores.max():
                ax.contour(
                    xx, yy, scores, levels=(0,), colors="#111827", linewidths=1.5
                )
            sns.scatterplot(
                x=X_train[:, 0],
                y=X_train[:, 1],
                hue=y_train,
                hue_order=(0, 1),
                palette={0: points[0], 1: points[1]},
                s=10,
                alpha=0.55,
                linewidth=0,
                legend=False,
                ax=ax,
            )
            C = float(run["C"])
            selected = bool(run["selected"])
            ax.set_title(
                f"C = {_format_c(C)}" + ("  •  selected" if selected else ""),
                fontsize=11,
                weight="bold" if selected else "normal",
            )
            if selected:
                for spine in ax.spines.values():
                    spine.set_edgecolor("#0f766e")
                    spine.set_linewidth(2.2)
            ax.set_xlim(x_limits)
            ax.set_ylim(y_limits)
            ax.set_xlabel("x1")
            ax.set_ylabel("x2")
            test_error = run["test_error"]
            metric_text = (
                f"C={_format_c(C)}" + (" (selected)" if selected else "") + "\n"
                f"Error train/val/test: {run['train_error']:.3f} / "
                f"{run['validation_error']:.3f} / "
                f"{f'{test_error:.3f}*' if selected else '—'}"
            )
            ax.text(
                0.5,
                -0.25,
                metric_text,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8.5,
                color="#1f2937",
                bbox={
                    "boxstyle": "round,pad=0.35",
                    "facecolor": "white",
                    "edgecolor": "#cbd5e1",
                    "alpha": 0.95,
                },
            )
        axes[row, 0].annotate(
            name.removesuffix(".npz").capitalize(),
            xy=(-0.34, 0.5),
            xycoords="axes fraction",
            rotation=90,
            ha="center",
            va="center",
            fontsize=12,
            weight="bold",
        )

    fig.suptitle("Linear SVM: datasets × C", fontsize=18, weight="bold", y=0.99)
    fig.text(
        0.5,
        0.965,
        "Metrics are classification errors (not accuracies); SVM scores are not probabilities, so BCE is omitted.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    fig.subplots_adjust(
        left=0.09, right=0.99, top=0.94, bottom=0.09, hspace=0.82, wspace=0.2
    )
    _save_figure(fig, output_path)
    plt.close(fig)


def run(data_dir: Path, output_dir: Path) -> None:
    """Fit all prescribed logistic candidates and write plots and results."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates: dict[str, list[dict[str, object]]] = {}
    svm_candidates: dict[str, list[dict[str, object]]] = {}
    histories: list[dict[str, object]] = []
    raw_datasets: dict[str, dict[str, np.ndarray]] = {}
    standardizers: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for filename in DATASETS:
        if filename not in EXPECTED:
            raise ValueError(f"Unexpected dataset configured: {filename}")
        data = load_archive(data_dir / filename)
        raw_datasets[filename] = data
        mean = data["X_train"].mean(axis=0)
        scale = data["X_train"].std(axis=0, ddof=0)
        scale[scale == 0] = 1.0
        standardizers[filename] = (mean, scale)
        standardized = {
            split: (data[f"X_{split}"] - mean) / scale
            for split in ("train", "val", "test")
        }

        runs: list[dict[str, object]] = []
        for penalty in LAMBDAS:
            weights, bias, history, elapsed = logistic_regression.train_candidate(
                standardized["train"],
                data["y_train"],
                standardized["val"],
                data["y_val"],
                penalty,
                learning_rate=LEARNING_RATE,
                updates=UPDATES,
                log_every=LOG_EVERY,
            )
            runs.append(
                {
                    "lambda": penalty,
                    "weights": weights,
                    "bias": bias,
                    "history": history,
                    "elapsed_seconds": elapsed,
                    "train_metrics": logistic_regression.metrics(
                        standardized["train"], data["y_train"], weights, bias, penalty
                    ),
                    "validation_metrics": logistic_regression.metrics(
                        standardized["val"], data["y_val"], weights, bias, penalty
                    ),
                }
            )

        # Validation error is the sole selection criterion; ties prefer stronger regularization.
        eligible_runs = [
            run for run in runs if float(run["lambda"]) in REQUIRED_LAMBDAS
        ]
        selected = min(
            eligible_runs,
            key=lambda run: (run["validation_metrics"]["error"], -float(run["lambda"])),
        )
        for run in runs:
            run["selected"] = run is selected
            run["test_metrics"] = (
                logistic_regression.metrics(
                    standardized["test"],
                    data["y_test"],
                    run["weights"],
                    run["bias"],
                    float(run["lambda"]),
                )
                if run is selected
                else None
            )
            filename_no_suffix = filename.removesuffix(".npz")
            for entry in run["history"]:
                histories.append(
                    {"dataset": filename_no_suffix, "lambda": run["lambda"], **entry}
                )
        candidates[filename] = runs

        # Fit all prescribed linear SVM C values; validation alone selects the candidate.
        svm_runs: list[dict[str, object]] = []
        for C in SVM_C_VALUES:
            model, fit_seconds = linear_svm.fit_candidate(
                standardized["train"], data["y_train"], C
            )
            svm_runs.append(
                {
                    "C": C,
                    "model": model,
                    "fit_seconds": fit_seconds,
                    "train_error": linear_svm.classification_error(
                        model, standardized["train"], data["y_train"]
                    ),
                    "validation_error": linear_svm.classification_error(
                        model, standardized["val"], data["y_val"]
                    ),
                    "test_error": None,
                }
            )
        selected_svm = min(
            svm_runs,
            key=lambda run: (run["validation_error"], float(run["C"])),
        )
        for run in svm_runs:
            run["selected"] = run is selected_svm
            if run is selected_svm:
                run["test_error"] = linear_svm.classification_error(
                    run["model"], standardized["test"], data["y_test"]
                )
        svm_candidates[filename] = svm_runs

    _plot_logistic_grid(
        output_dir / "logistic_grid.png", candidates, raw_datasets, standardizers
    )
    _plot_svm_grid(
        output_dir / "svm_grid.png", svm_candidates, raw_datasets, standardizers
    )

    result_rows: list[dict[str, object]] = []
    for filename, runs in candidates.items():
        dataset = filename.removesuffix(".npz")
        for run in runs:
            train = run["train_metrics"]
            validation = run["validation_metrics"]
            test = run["test_metrics"] or {}
            result_rows.append(
                {
                    "dataset": dataset,
                    "lambda": run["lambda"],
                    "required_candidate": float(run["lambda"]) in REQUIRED_LAMBDAS,
                    "selected_by_validation": run["selected"],
                    "updates": UPDATES,
                    "learning_rate": LEARNING_RATE,
                    "train_error": train["error"],
                    "validation_error": validation["error"],
                    "test_error_selected_only": test.get("error", ""),
                    "train_cross_entropy": train["cross_entropy"],
                    "validation_cross_entropy": validation["cross_entropy"],
                    "test_cross_entropy_selected_only": test.get("cross_entropy", ""),
                    "final_train_objective": train["objective"],
                    "training_seconds_including_diagnostics": run["elapsed_seconds"],
                }
            )

    with (output_dir / "logistic_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)

    with (output_dir / "logistic_training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(histories[0]))
        writer.writeheader()
        writer.writerows(histories)

    svm_rows: list[dict[str, object]] = []
    for filename, runs in svm_candidates.items():
        dataset = filename.removesuffix(".npz")
        for run in runs:
            svm_rows.append(
                {
                    "dataset": dataset,
                    "C": run["C"],
                    "selected_by_validation": run["selected"],
                    "train_error": run["train_error"],
                    "validation_error": run["validation_error"],
                    "test_error_selected_only": (
                        "" if run["test_error"] is None else run["test_error"]
                    ),
                    "fit_seconds_library_only": run["fit_seconds"],
                    "cross_entropy": "",
                }
            )
    with (output_dir / "svm_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(svm_rows[0]))
        writer.writeheader()
        writer.writerows(svm_rows)

    print(f"Saved decision-region grid: {output_dir / 'logistic_grid.png'}")
    print(f"Saved decision-region PDF:  {output_dir / 'logistic_grid.pdf'}")
    print(f"Saved candidate metrics:    {output_dir / 'logistic_results.csv'}")
    print(f"Saved training history:     {output_dir / 'logistic_training_history.csv'}")
    print(f"Saved SVM decision grid:     {output_dir / 'svm_grid.png'}")
    print(f"Saved SVM decision PDF:      {output_dir / 'svm_grid.pdf'}")
    print(f"Saved SVM candidate metrics: {output_dir / 'svm_results.csv'}")
    for filename, runs in candidates.items():
        selected = next(run for run in runs if run["selected"])
        test = selected["test_metrics"]
        print(
            f"{filename.removesuffix('.npz')}: selected λ={_format_lambda(float(selected['lambda']))}; "
            f"validation error={selected['validation_metrics']['error']:.4f}; "
            f"test error={test['error']:.4f}"
        )
    for filename, runs in svm_candidates.items():
        selected = next(run for run in runs if run["selected"])
        print(
            f"{filename.removesuffix('.npz')} SVM: selected C={_format_c(float(selected['C']))}; "
            f"validation error={selected['validation_error']:.4f}; "
            f"test error={selected['test_error']:.4f}"
        )
