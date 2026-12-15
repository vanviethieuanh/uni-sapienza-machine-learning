"""Run classifier experiments and render model-comparison decision regions."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import plotting
from .algorithms import feature_maps, linear_svm, logistic_regression, neural_network
from .load_data import EXPECTED, load_archive

REQUIRED_LAMBDAS = (0.0, 1e-3, 1e-2)
LAMBDAS = (*REQUIRED_LAMBDAS, 1e-1)
LEARNING_RATE = 0.1
UPDATES = 1000
LOG_EVERY = 10
DATASETS = ("linear.npz", "xor.npz", "circles.npz")
SVM_C_VALUES = (0.1, 1.0, 10.0)
NETWORK_WIDTHS = (2, 16)
NETWORK_LAMBDAS = (0.0, 1e-3)
NETWORK_SEEDS = (0, 1, 2)
NETWORK_LEARNING_RATE = 0.05
NONLINEAR_DATASETS = ("xor.npz", "circles.npz")
# Predeclared from the dataset description: XOR has 10% label flips.
TRAINING_CURVE_DATASET = "xor.npz"


def run(data_dir: Path, output_dir: Path) -> None:
    """Fit classifier candidates, select by validation, and save plots and results."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates: dict[str, list[dict[str, object]]] = {}
    svm_candidates: dict[str, list[dict[str, object]]] = {}
    network_candidates: dict[str, list[dict[str, object]]] = {}
    network_selections: dict[str, dict[str, object] | None] = {}
    network_config_summaries: list[dict[str, object]] = []
    mapped_candidates: dict[str, list[dict[str, object]]] = {}
    mapped_standardizers: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    mapped_histories: list[dict[str, object]] = []
    histories: list[dict[str, object]] = []
    network_histories: list[dict[str, object]] = []
    raw_datasets: dict[str, dict[str, np.ndarray]] = {}
    standardizers: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    network_check_complete = False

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
        if not network_check_complete:
            neural_network.check_implementation(standardized["train"], data["y_train"])
            network_check_complete = True
            print(
                "ReLU implementation checks passed: vectorized predictions and all gradient shapes."
            )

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

        network_runs: list[dict[str, object]] = []
        network_configs: list[dict[str, object]] = []
        for hidden_width in NETWORK_WIDTHS:
            for penalty in NETWORK_LAMBDAS:
                config_runs: list[dict[str, object]] = []
                for seed in NETWORK_SEEDS:
                    parameters, history, elapsed, failure = (
                        neural_network.train_candidate(
                            standardized["train"],
                            data["y_train"],
                            standardized["val"],
                            data["y_val"],
                            hidden_width=hidden_width,
                            penalty=penalty,
                            seed=seed,
                            learning_rate=NETWORK_LEARNING_RATE,
                            updates=UPDATES,
                            log_every=LOG_EVERY,
                        )
                    )
                    run = {
                        "hidden_width": hidden_width,
                        "lambda": penalty,
                        "seed": seed,
                        "parameters": parameters,
                        "history": history,
                        "elapsed_seconds": elapsed,
                        "failure": failure,
                        "train_metrics": neural_network.metrics(
                            standardized["train"], data["y_train"], parameters, penalty
                        ),
                        "validation_metrics": neural_network.metrics(
                            standardized["val"], data["y_val"], parameters, penalty
                        ),
                        "test_metrics": None,
                        "selected_config": False,
                    }
                    config_runs.append(run)
                    network_runs.append(run)
                    for entry in history:
                        network_histories.append(
                            {
                                "dataset": filename.removesuffix(".npz"),
                                "hidden_width": hidden_width,
                                "lambda": penalty,
                                "seed": seed,
                                "failure": failure or "",
                                **entry,
                            }
                        )

                complete = all(run["failure"] is None for run in config_runs)
                validation_errors = [
                    float(run["validation_metrics"]["error"]) for run in config_runs
                ]
                validation_mean = float(np.mean(validation_errors))
                validation_std = (
                    float(np.std(validation_errors, ddof=1))
                    if len(validation_errors) > 1
                    else float("nan")
                )
                config = {
                    "hidden_width": hidden_width,
                    "lambda": penalty,
                    "runs": config_runs,
                    "complete": complete,
                    "validation_error_mean": validation_mean,
                    "validation_error_std": validation_std,
                }
                network_configs.append(config)

        eligible_network_configs = [
            config for config in network_configs if config["complete"]
        ]
        selected_network = (
            min(
                eligible_network_configs,
                key=lambda config: (
                    config["validation_error_mean"],
                    int(config["hidden_width"]),
                    -float(config["lambda"]),
                ),
            )
            if eligible_network_configs
            else None
        )
        for config in network_configs:
            config_selected = config is selected_network
            selected_runs = config["runs"] if config_selected else []
            for run in config["runs"]:
                run["selected_config"] = config_selected
                if config_selected:
                    run["test_metrics"] = neural_network.metrics(
                        standardized["test"],
                        data["y_test"],
                        run["parameters"],
                        float(config["lambda"]),
                    )

            test_errors = [run["test_metrics"]["error"] for run in selected_runs]
            test_losses = [
                run["test_metrics"]["cross_entropy"] for run in selected_runs
            ]
            train_errors = [run["train_metrics"]["error"] for run in config["runs"]]
            train_losses = [
                run["train_metrics"]["cross_entropy"] for run in config["runs"]
            ]
            validation_losses = [
                run["validation_metrics"]["cross_entropy"] for run in config["runs"]
            ]
            train_error_mean, train_error_std = plotting._mean_and_sample_std(
                train_errors
            )
            validation_error_mean, validation_error_std = plotting._mean_and_sample_std(
                validation_errors
            )
            train_loss_mean, train_loss_std = plotting._mean_and_sample_std(
                train_losses
            )
            validation_loss_mean, validation_loss_std = plotting._mean_and_sample_std(
                validation_losses
            )
            run_times = [float(run["elapsed_seconds"]) for run in config["runs"]]
            network_config_summaries.append(
                {
                    "dataset": filename.removesuffix(".npz"),
                    "hidden_width": config["hidden_width"],
                    "lambda": config["lambda"],
                    "runs_required": len(NETWORK_SEEDS),
                    "runs_completed": sum(
                        run["failure"] is None for run in config["runs"]
                    ),
                    "eligible_for_selection": config["complete"],
                    "selected_by_validation": config_selected,
                    "train_error_mean": train_error_mean,
                    "train_error_sample_std": train_error_std,
                    "validation_error_mean": validation_error_mean,
                    "validation_error_sample_std": validation_error_std,
                    "train_cross_entropy_mean": train_loss_mean,
                    "train_cross_entropy_sample_std": train_loss_std,
                    "validation_cross_entropy_mean": validation_loss_mean,
                    "validation_cross_entropy_sample_std": validation_loss_std,
                    "test_error_mean_selected_only": (
                        float(np.mean(test_errors)) if test_errors else ""
                    ),
                    "test_error_sample_std_selected_only": (
                        float(np.std(test_errors, ddof=1))
                        if len(test_errors) > 1
                        else ""
                    ),
                    "test_cross_entropy_mean_selected_only": (
                        float(np.mean(test_losses)) if test_losses else ""
                    ),
                    "test_cross_entropy_sample_std_selected_only": (
                        float(np.std(test_losses, ddof=1))
                        if len(test_losses) > 1
                        else ""
                    ),
                    "mean_training_seconds_including_diagnostics": float(
                        np.mean(run_times)
                    ),
                    "training_seconds_sample_std": float(np.std(run_times, ddof=1)),
                    "failure_details": " | ".join(
                        f"seed {run['seed']}: {run['failure']}"
                        for run in config["runs"]
                        if run["failure"] is not None
                    ),
                }
            )

        if selected_network is None:
            network_selections[filename] = None
        else:
            network_selections[filename] = selected_network
        network_candidates[filename] = network_runs

    for filename in NONLINEAR_DATASETS:
        dataset = filename.removesuffix(".npz")
        data = raw_datasets[filename]
        mapped = {
            split: feature_maps.transform(dataset, data[f"X_{split}"])
            for split in ("train", "val", "test")
        }
        mapped_mean = mapped["train"].mean(axis=0)
        mapped_scale = mapped["train"].std(axis=0, ddof=0)
        mapped_scale[mapped_scale == 0] = 1.0
        mapped_standardizers[filename] = (mapped_mean, mapped_scale)
        standardized_mapped = {
            split: (features - mapped_mean) / mapped_scale
            for split, features in mapped.items()
        }

        runs: list[dict[str, object]] = []
        for penalty in REQUIRED_LAMBDAS:
            weights, bias, history, elapsed = logistic_regression.train_candidate(
                standardized_mapped["train"],
                data["y_train"],
                standardized_mapped["val"],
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
                        standardized_mapped["train"],
                        data["y_train"],
                        weights,
                        bias,
                        penalty,
                    ),
                    "validation_metrics": logistic_regression.metrics(
                        standardized_mapped["val"],
                        data["y_val"],
                        weights,
                        bias,
                        penalty,
                    ),
                    "test_metrics": None,
                }
            )

        selected_mapped = min(
            runs,
            key=lambda run: (
                run["validation_metrics"]["error"],
                -float(run["lambda"]),
            ),
        )
        for run in runs:
            run["selected"] = run is selected_mapped
            if run is selected_mapped:
                run["test_metrics"] = logistic_regression.metrics(
                    standardized_mapped["test"],
                    data["y_test"],
                    run["weights"],
                    run["bias"],
                    float(run["lambda"]),
                )
            for entry in run["history"]:
                mapped_histories.append(
                    {
                        "dataset": dataset,
                        "lambda": run["lambda"],
                        **entry,
                    }
                )
        mapped_candidates[filename] = runs

    plotting._plot_logistic_grid(
        output_dir / "logistic_grid.png", candidates, raw_datasets, standardizers
    )
    plotting._plot_svm_grid(
        output_dir / "svm_grid.png", svm_candidates, raw_datasets, standardizers
    )
    plotting._plot_network_grid(
        output_dir / "neural_network_grid.png",
        network_selections,
        raw_datasets,
        standardizers,
    )
    plotting._plot_nonlinear_comparison(
        output_dir / "nonlinear_comparison.png",
        raw_datasets,
        standardizers,
        candidates,
        mapped_candidates,
        mapped_standardizers,
        network_selections,
    )
    curve_dataset = TRAINING_CURVE_DATASET
    selected_logistic_curve = next(
        run for run in candidates[curve_dataset] if run["selected"]
    )
    plotting._plot_training_curves(
        output_dir / "training_curves_xor.png",
        curve_dataset,
        float(selected_logistic_curve["lambda"]),
        network_selections[curve_dataset],
        histories,
        network_histories,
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

    mapped_rows: list[dict[str, object]] = []
    for filename, runs in mapped_candidates.items():
        dataset = filename.removesuffix(".npz")
        for run in runs:
            train = run["train_metrics"]
            validation = run["validation_metrics"]
            test = run["test_metrics"] or {}
            mapped_rows.append(
                {
                    "dataset": dataset,
                    "feature_map": "x1_x2_x1x2"
                    if dataset == "xor"
                    else "x1_x2_x1_squared_plus_x2_squared",
                    "lambda": run["lambda"],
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
    with (output_dir / "mapped_logistic_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(mapped_rows[0]))
        writer.writeheader()
        writer.writerows(mapped_rows)
    with (output_dir / "mapped_logistic_training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(mapped_histories[0]))
        writer.writeheader()
        writer.writerows(mapped_histories)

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

    network_rows: list[dict[str, object]] = []
    for filename, runs in network_candidates.items():
        dataset = filename.removesuffix(".npz")
        for run in runs:
            train = run["train_metrics"]
            validation = run["validation_metrics"]
            test = run["test_metrics"] or {}
            network_rows.append(
                {
                    "dataset": dataset,
                    "hidden_width": run["hidden_width"],
                    "lambda": run["lambda"],
                    "seed": run["seed"],
                    "selected_configuration": run["selected_config"],
                    "updates_completed": run["history"][-1]["update"],
                    "failure": run["failure"] or "",
                    "train_error": train["error"],
                    "validation_error": validation["error"],
                    "test_error_selected_configuration_only": test.get("error", ""),
                    "train_cross_entropy": train["cross_entropy"],
                    "validation_cross_entropy": validation["cross_entropy"],
                    "test_cross_entropy_selected_configuration_only": test.get(
                        "cross_entropy", ""
                    ),
                    "final_train_objective": train["objective"],
                    "training_seconds_including_diagnostics": run["elapsed_seconds"],
                }
            )
    with (output_dir / "neural_network_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(network_rows[0]))
        writer.writeheader()
        writer.writerows(network_rows)

    with (output_dir / "neural_network_config_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(network_config_summaries[0]))
        writer.writeheader()
        writer.writerows(network_config_summaries)

    with (output_dir / "neural_network_training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(network_histories[0]))
        writer.writeheader()
        writer.writerows(network_histories)

    print(f"Saved decision-region grid: {output_dir / 'logistic_grid.png'}")
    print(f"Saved decision-region PDF:  {output_dir / 'logistic_grid.pdf'}")
    print(f"Saved candidate metrics:    {output_dir / 'logistic_results.csv'}")
    print(f"Saved training history:     {output_dir / 'logistic_training_history.csv'}")
    print(f"Saved SVM decision grid:     {output_dir / 'svm_grid.png'}")
    print(f"Saved SVM decision PDF:      {output_dir / 'svm_grid.pdf'}")
    print(f"Saved SVM candidate metrics: {output_dir / 'svm_results.csv'}")
    print(f"Saved network decision grid: {output_dir / 'neural_network_grid.png'}")
    print(f"Saved network decision PDF:  {output_dir / 'neural_network_grid.pdf'}")
    print(f"Saved network run metrics:   {output_dir / 'neural_network_results.csv'}")
    print(
        f"Saved network config summary:{output_dir / 'neural_network_config_summary.csv'}"
    )
    print(
        f"Saved network history:       {output_dir / 'neural_network_training_history.csv'}"
    )
    print(f"Saved nonlinear comparison:  {output_dir / 'nonlinear_comparison.png'}")
    print(f"Saved nonlinear comparison PDF: {output_dir / 'nonlinear_comparison.pdf'}")
    print(
        f"Saved mapped logistic results: {output_dir / 'mapped_logistic_results.csv'}"
    )
    print(
        f"Saved mapped logistic history: {output_dir / 'mapped_logistic_training_history.csv'}"
    )
    print(f"Saved selected training curves: {output_dir / 'training_curves_xor.png'}")
    print(
        f"Saved selected training curve PDF: {output_dir / 'training_curves_xor.pdf'}"
    )
    for filename, runs in candidates.items():
        selected = next(run for run in runs if run["selected"])
        test = selected["test_metrics"]
        print(
            f"{filename.removesuffix('.npz')}: selected λ={plotting._format_lambda(float(selected['lambda']))}; "
            f"validation error={selected['validation_metrics']['error']:.4f}; "
            f"test error={test['error']:.4f}"
        )
    for filename, runs in svm_candidates.items():
        selected = next(run for run in runs if run["selected"])
        print(
            f"{filename.removesuffix('.npz')} SVM: selected C={plotting._format_c(float(selected['C']))}; "
            f"validation error={selected['validation_error']:.4f}; "
            f"test error={selected['test_error']:.4f}"
        )
    for filename, selection in network_selections.items():
        if selection is None:
            print(
                f"{filename.removesuffix('.npz')} ReLU network: no configuration selected"
            )
            continue
        test_errors = [run["test_metrics"]["error"] for run in selection["runs"]]
        test_error_mean, test_error_std = plotting._mean_and_sample_std(test_errors)
        print(
            f"{filename.removesuffix('.npz')} ReLU network: selected h={selection['hidden_width']}, "
            f"λ={plotting._format_lambda(float(selection['lambda']))}; "
            f"mean validation error={selection['validation_error_mean']:.4f}; "
            f"test error={test_error_mean:.4f}±{test_error_std:.4f}"
        )
    for filename, runs in mapped_candidates.items():
        selected = next(run for run in runs if run["selected"])
        print(
            f"{filename.removesuffix('.npz')} mapped logistic: "
            f"selected λ={plotting._format_lambda(float(selected['lambda']))}; "
            f"validation error={selected['validation_metrics']['error']:.4f}; "
            f"test error={selected['test_metrics']['error']:.4f}"
        )
