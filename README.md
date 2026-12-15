# Dataset commands

Run the Click commands from the project environment:

```bash
uv run uni-sapienza-machine-learning generate
uv run uni-sapienza-machine-learning validate
uv run uni-sapienza-machine-learning plot
uv run uni-sapienza-machine-learning analyse
```

`generate` writes the datasets, manifest, dataset documentation, and preview under the repository root. `validate` checks the default datasets, or accepts archive paths as arguments. `plot` renders `assets/dataset-preview.pdf` from existing archives without regenerating them. `analyse` trains original-feature logistic regression for all three datasets at the required regularization values plus an extra exploratory `λ=0.1`, a linear SVM over the required `C` values, the prescribed one-hidden-layer ReLU networks over widths, regularization values, and seeds, and mapped-feature logistic regression for XOR and circles. It writes padded, high-resolution PNG and PDF decision-region grids, selected XOR training curves, and CSV metrics and training histories under `out/`. Model selection uses validation error only; test metrics are evaluated only for selected candidates. The network boundary uses seed 0 from the configuration selected by mean validation error across all three seeds. The XOR curve dataset is predeclared based on its described label noise. Use `--output-dir PATH` with `generate`, `plot`, or `analyse` to select another output directory; `analyse` also accepts `--data-dir PATH`.

The original script entry points are also retained: `python src/generate_data.py` and `python src/load_data.py`.
