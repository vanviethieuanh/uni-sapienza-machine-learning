"""Click command-line interface for dataset generation and inspection."""

from pathlib import Path

import click

from . import analyse as analysis
from . import generate_data, load_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@click.group()
def cli():
    """Generate, validate, and plot the supplied homework datasets."""


@cli.command()
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=PROJECT_ROOT,
    show_default=True,
    help="Directory in which data/ and assets/ will be created.",
)
def generate(output_dir):
    """Regenerate the datasets, manifest, documentation, and preview."""
    generate_data.generate(output_dir)


@cli.command()
@click.argument("archives", nargs=-1, type=click.Path(path_type=Path))
def validate(archives):
    """Validate the default datasets or the ARCHIVES provided."""
    paths = archives or tuple(
        PROJECT_ROOT / "data" / name for name in load_data.EXPECTED
    )
    try:
        load_data.validate_paths(paths)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise click.ClickException(str(error)) from error


@cli.command()
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=PROJECT_ROOT,
    show_default=True,
    help="Directory containing data/ and receiving assets/dataset-preview.pdf.",
)
def plot(output_dir):
    """Render the dataset preview from existing archives, without regenerating them."""
    try:
        generate_data.plot_existing(output_dir)
    except (OSError, KeyError, ValueError) as error:
        raise click.ClickException(str(error)) from error


@cli.command()
@click.option(
    "--data-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=PROJECT_ROOT / "data",
    show_default=True,
    help="Directory containing linear.npz, xor.npz, and circles.npz.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=PROJECT_ROOT / "out",
    show_default=True,
    help="Directory receiving plots and machine-readable results.",
)
def analyse(data_dir, output_dir):
    """Run classifier and mapped-feature experiments, then render comparisons."""
    try:
        analysis.run(data_dir, output_dir)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise click.ClickException(str(error)) from error
