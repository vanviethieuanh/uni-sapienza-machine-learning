# Dataset commands

Run the Click commands from the project environment:

```bash
uv run uni-sapienza-machine-learning generate
uv run uni-sapienza-machine-learning validate
uv run uni-sapienza-machine-learning plot
uv run uni-sapienza-machine-learning analyse
```

`generate` writes the datasets, manifest, dataset documentation, and preview under the repository root. `validate` checks the default datasets, or accepts archive paths as arguments. `plot` renders `assets/dataset-preview.pdf` from existing archives without regenerating them. `analyse` trains logistic regression for all three datasets at the required regularization values plus an extra exploratory `λ=0.1`, and a linear SVM over the required `C` values. It writes padded, high-resolution PNG and PDF decision-region grids plus CSV metrics under `out/`. Logistic selection uses only the required regularization values; both model families select by validation error and evaluate test error only for the selected candidate. Use `--output-dir PATH` with `generate`, `plot`, or `analyse` to select another output directory; `analyse` also accepts `--data-dir PATH`.

The original script entry points are also retained: `python src/generate_data.py` and `python src/load_data.py`.
