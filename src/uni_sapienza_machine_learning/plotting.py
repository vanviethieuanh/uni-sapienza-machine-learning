"""Plotting helpers for classifier comparison experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import ListedColormap

from .algorithms import feature_maps, logistic_regression, neural_network

DATASETS = ("linear.npz", "xor.npz", "circles.npz")
NONLINEAR_DATASETS = ("xor.npz", "circles.npz")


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


def _mean_and_sample_std(values: list[float]) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=1))


def _plot_training_curves(
    output_path: Path,
    dataset: str,
    logistic_lambda: float,
    network_selection: dict[str, object] | None,
    logistic_history: list[dict[str, object]],
    network_history: list[dict[str, object]],
) -> None:
    """Plot the selected logistic and network diagnostics over training updates."""
    dataset_name = dataset.removesuffix(".npz")
    logistic_rows = sorted(
        (
            row
            for row in logistic_history
            if row["dataset"] == dataset_name
            and float(row["lambda"]) == logistic_lambda
        ),
        key=lambda row: int(row["update"]),
    )
    if not logistic_rows:
        raise ValueError(f"Missing selected logistic history for {dataset_name}")

    network_rows: dict[int, list[dict[str, object]]] = {}
    if network_selection is not None:
        for seed in (0, 1, 2):
            network_rows[seed] = sorted(
                (
                    row
                    for row in network_history
                    if row["dataset"] == dataset_name
                    and int(row["hidden_width"])
                    == int(network_selection["hidden_width"])
                    and float(row["lambda"]) == float(network_selection["lambda"])
                    and int(row["seed"]) == seed
                ),
                key=lambda row: int(row["update"]),
            )
        if any(not rows for rows in network_rows.values()):
            raise ValueError(
                f"Missing selected network seed histories for {dataset_name}"
            )

    metric_specs = (
        ("train_objective", "Regularized training objective"),
        ("validation_cross_entropy", "Unregularized validation cross-entropy"),
        ("train_error", "Training classification error"),
        ("validation_error", "Validation classification error"),
    )
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), squeeze=False)
    network_colors = {0: "#d97706", 1: "#7c3aed", 2: "#059669"}

    for ax, (metric, label) in zip(axes.flat, metric_specs):
        logistic_updates = np.array([int(row["update"]) for row in logistic_rows])
        logistic_values = np.array([float(row[metric]) for row in logistic_rows])
        ax.plot(
            logistic_updates,
            logistic_values,
            color="#1d4ed8",
            linewidth=2.4,
            label=f"Logistic λ={_format_lambda(logistic_lambda)}",
        )

        if network_rows:
            seed_updates = np.array(
                [int(row["update"]) for row in network_rows[0]], dtype=int
            )
            seed_values = np.stack(
                [
                    np.array([float(row[metric]) for row in network_rows[seed]])
                    for seed in (0, 1, 2)
                ]
            )
            means = np.mean(seed_values, axis=0)
            sample_stds = np.std(seed_values, axis=0, ddof=1)
            ax.fill_between(
                seed_updates,
                means - sample_stds,
                means + sample_stds,
                color="#f97316",
                alpha=0.16,
                label="Network mean ± 1 sample SD",
            )
            for seed in (0, 1, 2):
                rows = network_rows[seed]
                updates = np.array([int(row["update"]) for row in rows])
                values = np.array([float(row[metric]) for row in rows])
                ax.plot(
                    updates,
                    values,
                    color=network_colors[seed],
                    linewidth=1.0,
                    alpha=0.72,
                    label=f"Network seed {seed}",
                )
            ax.plot(
                seed_updates,
                means,
                color="#c2410c",
                linewidth=2.4,
                label="Network seed mean",
            )

        ax.set_title(label, fontsize=11, weight="bold")
        ax.set_xlabel("Full-gradient update")
        ax.set_ylabel(label)
        ax.set_xlim(left=0, right=max(int(row["update"]) for row in logistic_rows))
        ax.grid(True, alpha=0.25)

    if network_selection is None:
        network_description = "No network configuration selected"
    else:
        network_description = (
            f"Network h={network_selection['hidden_width']}, "
            f"λ={_format_lambda(float(network_selection['lambda']))}, seeds 0–2"
        )
    fig.suptitle(
        f"{dataset_name.capitalize()} training curves: "
        f"logistic λ={_format_lambda(logistic_lambda)}; {network_description}",
        fontsize=15,
        weight="bold",
        y=0.99,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=min(len(labels), 6),
        frameon=True,
        fontsize=8,
    )
    fig.text(
        0.5,
        0.025,
        "The network band is mean ± one sample standard deviation (ddof=1) across seeds at each update. "
        "The two losses are distinct: regularized training objective vs. unregularized validation BCE.",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )
    fig.subplots_adjust(
        left=0.09, right=0.98, top=0.84, bottom=0.12, hspace=0.32, wspace=0.24
    )
    _save_figure(fig, output_path)
    plt.close(fig)


def _plot_network_grid(
    output_path: Path,
    selections: dict[str, dict[str, object] | None],
    raw_data: dict[str, dict[str, np.ndarray]],
    standardizers: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Plot the selected configuration's seed-zero network boundary per dataset."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), squeeze=False)
    region_map = ListedColormap(("#dbeafe", "#ffedd5"))
    points = ("#1d4ed8", "#c2410c")

    for column, name in enumerate(DATASETS):
        ax = axes[0, column]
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
        xx, yy = np.meshgrid(np.linspace(*x_limits, 240), np.linspace(*y_limits, 240))
        grid_raw = np.column_stack((xx.ravel(), yy.ravel()))
        grid = (grid_raw - mean) / scale
        selection = selections[name]

        if selection is not None:
            seed_zero = next(run for run in selection["runs"] if run["seed"] == 0)
            probabilities = neural_network.predict_proba(grid, seed_zero["parameters"])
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
            ax.set_title(
                f"h={selection['hidden_width']}, λ={_format_lambda(selection['lambda'])}; seed 0",
                fontsize=11,
                weight="bold",
            )
            for spine in ax.spines.values():
                spine.set_edgecolor("#0f766e")
                spine.set_linewidth(2.2)

            selected_runs = selection["runs"]
            train_errors = [run["train_metrics"]["error"] for run in selected_runs]
            validation_errors = [
                run["validation_metrics"]["error"] for run in selected_runs
            ]
            test_errors = [run["test_metrics"]["error"] for run in selected_runs]
            train_losses = [
                run["train_metrics"]["cross_entropy"] for run in selected_runs
            ]
            validation_losses = [
                run["validation_metrics"]["cross_entropy"] for run in selected_runs
            ]
            test_losses = [
                run["test_metrics"]["cross_entropy"] for run in selected_runs
            ]
            train_error_mean, train_error_std = _mean_and_sample_std(train_errors)
            val_error_mean, val_error_std = _mean_and_sample_std(validation_errors)
            test_error_mean, test_error_std = _mean_and_sample_std(test_errors)
            train_loss_mean, train_loss_std = _mean_and_sample_std(train_losses)
            val_loss_mean, val_loss_std = _mean_and_sample_std(validation_losses)
            test_loss_mean, test_loss_std = _mean_and_sample_std(test_losses)
            annotation = (
                f"Error train/val/test: {train_error_mean:.3f}±{train_error_std:.3f} / "
                f"{val_error_mean:.3f}±{val_error_std:.3f} / "
                f"{test_error_mean:.3f}±{test_error_std:.3f}*\n"
                f"BCE train/val/test: {train_loss_mean:.4f}±{train_loss_std:.4f} / "
                f"{val_loss_mean:.4f}±{val_loss_std:.4f} / "
                f"{test_loss_mean:.4f}±{test_loss_std:.4f}*"
            )
        else:
            ax.set_facecolor("#f1f5f9")
            ax.text(
                0.5,
                0.5,
                "No complete network configuration\nwas eligible for selection",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=11,
            )
            ax.set_title("No selected network", fontsize=11)
            annotation = "No test evaluation; all configurations had a failed run."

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
        ax.set_xlim(x_limits)
        ax.set_ylim(y_limits)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.text(
            0.5,
            -0.22,
            annotation,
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
        ax.annotate(
            name.removesuffix(".npz").capitalize(),
            xy=(0.5, 1.1),
            xycoords="axes fraction",
            ha="center",
            va="bottom",
            fontsize=12,
            weight="bold",
        )

    fig.suptitle(
        "Selected ReLU network decision regions", fontsize=18, weight="bold", y=1.04
    )
    fig.text(
        0.5,
        0.98,
        "Blue = class 0, orange = class 1. Boundary uses seed 0; metrics are mean ± sample SD over seeds 0, 1, 2. "
        "*Test metrics are after validation selection.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.87, bottom=0.2, wspace=0.22)
    _save_figure(fig, output_path)
    plt.close(fig)


def _plot_nonlinear_comparison(
    output_path: Path,
    raw_data: dict[str, dict[str, np.ndarray]],
    standardizers: dict[str, tuple[np.ndarray, np.ndarray]],
    original_logistic: dict[str, list[dict[str, object]]],
    mapped_logistic: dict[str, list[dict[str, object]]],
    mapped_standardizers: dict[str, tuple[np.ndarray, np.ndarray]],
    network_selections: dict[str, dict[str, object] | None],
) -> None:
    """Compare original logistic, mapped logistic, and selected network boundaries."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), squeeze=False)
    region_map = ListedColormap(("#dbeafe", "#ffedd5"))
    points = ("#1d4ed8", "#c2410c")

    for row, filename in enumerate(NONLINEAR_DATASETS):
        dataset = filename.removesuffix(".npz")
        raw = raw_data[filename]
        X_train, y_train = raw["X_train"], raw["y_train"]
        original_mean, original_scale = standardizers[filename]
        mapped_mean, mapped_scale = mapped_standardizers[filename]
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
        xx, yy = np.meshgrid(np.linspace(*x_limits, 240), np.linspace(*y_limits, 240))
        grid_raw = np.column_stack((xx.ravel(), yy.ravel()))
        original_grid = (grid_raw - original_mean) / original_scale
        mapped_grid = (
            feature_maps.transform(dataset, grid_raw) - mapped_mean
        ) / mapped_scale
        selected_original = next(
            run for run in original_logistic[filename] if run["selected"]
        )
        selected_mapped = next(
            run for run in mapped_logistic[filename] if run["selected"]
        )
        selected_network = network_selections[filename]
        models: list[dict[str, object]] = [
            {"kind": "original", "run": selected_original},
            {"kind": "mapped", "run": selected_mapped},
            {"kind": "network", "run": selected_network},
        ]

        for column, panel in enumerate(models):
            ax = axes[row, column]
            kind = panel["kind"]
            selected = panel["run"]
            annotation: str
            if kind == "original":
                probabilities = logistic_regression.sigmoid(
                    original_grid @ selected["weights"] + float(selected["bias"])
                )
                train_metrics = selected["train_metrics"]
                validation_metrics = selected["validation_metrics"]
                test_metrics = selected["test_metrics"]
                label = (
                    f"Original logistic, λ={_format_lambda(float(selected['lambda']))}"
                )
                annotation = (
                    f"Error train/val/test: {train_metrics['error']:.3f} / "
                    f"{validation_metrics['error']:.3f} / {test_metrics['error']:.3f}*\n"
                    f"BCE train/val/test: {train_metrics['cross_entropy']:.4f} / "
                    f"{validation_metrics['cross_entropy']:.4f} / "
                    f"{test_metrics['cross_entropy']:.4f}*"
                )
            elif kind == "mapped":
                probabilities = logistic_regression.sigmoid(
                    mapped_grid @ selected["weights"] + float(selected["bias"])
                )
                train_metrics = selected["train_metrics"]
                validation_metrics = selected["validation_metrics"]
                test_metrics = selected["test_metrics"]
                feature_label = "x1×x2" if dataset == "xor" else "x1²+x2²"
                label = (
                    f"Mapped logistic ({feature_label}), "
                    f"λ={_format_lambda(float(selected['lambda']))}"
                )
                annotation = (
                    f"Error train/val/test: {train_metrics['error']:.3f} / "
                    f"{validation_metrics['error']:.3f} / {test_metrics['error']:.3f}*\n"
                    f"BCE train/val/test: {train_metrics['cross_entropy']:.4f} / "
                    f"{validation_metrics['cross_entropy']:.4f} / "
                    f"{test_metrics['cross_entropy']:.4f}*"
                )
            elif selected is None:
                probabilities = None
                label = "ReLU network (no eligible selection)"
                annotation = "No complete network configuration was selected."
            else:
                seed_zero = next(run for run in selected["runs"] if run["seed"] == 0)
                probabilities = neural_network.predict_proba(
                    original_grid, seed_zero["parameters"]
                )
                label = (
                    f"ReLU network h={selected['hidden_width']}, "
                    f"λ={_format_lambda(float(selected['lambda']))}; seed 0"
                )
                selected_runs = selected["runs"]
                split_stats: dict[str, tuple[float, float, float, float]] = {}
                for split in ("train", "validation", "test"):
                    split_metrics = [run[f"{split}_metrics"] for run in selected_runs]
                    error_mean, error_std = _mean_and_sample_std(
                        [item["error"] for item in split_metrics]
                    )
                    loss_mean, loss_std = _mean_and_sample_std(
                        [item["cross_entropy"] for item in split_metrics]
                    )
                    split_stats[split] = (error_mean, error_std, loss_mean, loss_std)
                annotation = (
                    "Error train/val/test: "
                    + " / ".join(
                        f"{split_stats[split][0]:.3f}±{split_stats[split][1]:.3f}"
                        + ("*" if split == "test" else "")
                        for split in ("train", "validation", "test")
                    )
                    + "\nBCE train/val/test: "
                    + " / ".join(
                        f"{split_stats[split][2]:.4f}±{split_stats[split][3]:.4f}"
                        + ("*" if split == "test" else "")
                        for split in ("train", "validation", "test")
                    )
                )

            if probabilities is None:
                ax.set_facecolor("#f1f5f9")
                ax.text(
                    0.5,
                    0.5,
                    "No eligible model",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                )
            else:
                regions = (probabilities >= 0.5).astype(int).reshape(xx.shape)
                ax.contourf(
                    xx,
                    yy,
                    regions,
                    levels=(-0.5, 0.5, 1.5),
                    cmap=region_map,
                    alpha=0.85,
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
            ax.set_title(label, fontsize=10, weight="bold")
            ax.set_xlim(x_limits)
            ax.set_ylim(y_limits)
            ax.set_xlabel("x1")
            ax.set_ylabel("x2")
            ax.text(
                0.5,
                -0.28,
                annotation,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8,
                color="#1f2937",
                bbox={
                    "boxstyle": "round,pad=0.35",
                    "facecolor": "white",
                    "edgecolor": "#cbd5e1",
                    "alpha": 0.95,
                },
            )
        axes[row, 0].annotate(
            dataset.capitalize(),
            xy=(-0.3, 0.5),
            xycoords="axes fraction",
            rotation=90,
            ha="center",
            va="center",
            fontsize=12,
            weight="bold",
        )

    fig.suptitle(
        "Nonlinear feature maps: boundary comparison",
        fontsize=18,
        weight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        0.97,
        "Blue = class 0, orange = class 1. Test metrics shown only after validation selection; "
        "network metrics are mean ± sample SD across three seeds.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    fig.subplots_adjust(
        left=0.07, right=0.99, top=0.88, bottom=0.18, hspace=0.75, wspace=0.22
    )
    _save_figure(fig, output_path)
    plt.close(fig)
