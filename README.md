# Dataset commands

Run the Click commands from the project environment:

```bash
uv run uni-sapienza-machine-learning generate
uv run uni-sapienza-machine-learning validate
uv run uni-sapienza-machine-learning plot
```

`generate` writes the datasets, manifest, dataset documentation, and preview under the repository root. `validate` checks the default datasets, or accepts archive paths as arguments. `plot` renders `assets/dataset-preview.pdf` from existing archives without regenerating them. Use `--output-dir PATH` with `generate` or `plot` to select another directory.

The original script entry points are also retained: `python src/generate_data.py` and `python src/load_data.py`.
