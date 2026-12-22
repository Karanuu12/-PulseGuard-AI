"""Plot timestamped average RGB measurements from a CSV file.

Reads a CSV produced by ``rgb_extract.py`` with columns ``timestamp``,
``r_mean``, ``g_mean`` and ``b_mean``, and saves a line plot of the three
channels against time as a PNG. The plot is rendered with Matplotlib's
non-interactive Agg backend, so no display window is opened.

Usage (from the project root)::

    python -m pulseguard.video_processing.plot_rgb [INPUT [OUTPUT]]

Defaults are ``experiments/rgb_sample.csv`` and
``experiments/rgb_plot.png``. No data is fabricated: missing, empty,
malformed, or wrongly-columned input raises a clear error instead of
producing a plot.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

__all__ = ["plot_rgb", "main", "REQUIRED_COLUMNS", "DEFAULT_INPUT", "DEFAULT_OUTPUT"]

REQUIRED_COLUMNS: tuple[str, ...] = ("timestamp", "r_mean", "g_mean", "b_mean")

# column -> (legend label, line colour)
CHANNELS: tuple[tuple[str, str, str], ...] = (
    ("r_mean", "Red", "red"),
    ("g_mean", "Green", "green"),
    ("b_mean", "Blue", "blue"),
)

DEFAULT_INPUT = Path("experiments/rgb_sample.csv")
DEFAULT_OUTPUT = Path("experiments/rgb_plot.png")


def plot_rgb(
    csv_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
) -> Path:
    """Plot mean RGB channels against timestamp and save the figure as PNG.

    Args:
        csv_path: CSV file with columns ``timestamp``, ``r_mean``,
            ``g_mean``, ``b_mean`` (extra columns are ignored).
        output_path: Destination PNG path; parent directories are created.

    Returns:
        The output PNG path.

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist or is not a file.
        ImportError: If pandas or matplotlib is not installed.
        ValueError: If the CSV is empty or unparseable, is missing any
            required column, contains no data rows, or a required column
            holds non-numeric values.
    """
    csv_path = Path(csv_path)
    output_path = Path(output_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"RGB CSV file not found: {csv_path}")

    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas is required to read RGB CSV files, but it is not "
            "installed. Install it with `pip install pandas` "
            "(or `pip install -e .[research]` from the project root)."
        ) from exc

    try:
        dataframe = pd.read_csv(csv_path)
    except Exception as exc:
        raise ValueError(f"Could not read RGB CSV file {csv_path}: {exc}") from exc

    dataframe.columns = [str(column).strip() for column in dataframe.columns]
    missing = [column for column in REQUIRED_COLUMNS if column not in dataframe.columns]
    if missing:
        raise ValueError(
            f"RGB CSV file {csv_path} is missing required column(s): "
            f"{', '.join(missing)} (required: {', '.join(REQUIRED_COLUMNS)})"
        )
    if len(dataframe) == 0:
        raise ValueError(
            f"RGB CSV file {csv_path} contains no data rows; "
            "refusing to fabricate a plot from empty input"
        )

    for column in REQUIRED_COLUMNS:
        try:
            dataframe[column] = pd.to_numeric(dataframe[column])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Column {column!r} in {csv_path} contains non-numeric values: {exc}"
            ) from exc

    try:
        import matplotlib

        matplotlib.use("Agg")  # headless: never opens an interactive window
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to plot RGB measurements, but it is "
            "not installed. Install it with `pip install matplotlib` "
            "(or `pip install -e .[research]` from the project root)."
        ) from exc

    figure, axes = plt.subplots(figsize=(10, 6))
    try:
        for column, label, colour in CHANNELS:
            axes.plot(
                dataframe["timestamp"],
                dataframe[column],
                label=label,
                color=colour,
                linewidth=1.0,
            )
        axes.set_title(f"Average RGB intensity over time ({csv_path.name})")
        axes.set_xlabel("Time (seconds)")
        axes.set_ylabel("Average RGB intensity")
        axes.grid(True, which="major", alpha=0.3)
        axes.legend()
        figure.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, format="png", dpi=150)
    finally:
        plt.close(figure)

    return output_path


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ``plot_rgb [INPUT [OUTPUT]]``.

    Both paths are optional and default to ``experiments/rgb_sample.csv``
    and ``experiments/rgb_plot.png`` (relative to the current directory).
    """
    parser = argparse.ArgumentParser(
        description="Plot average RGB intensity versus time from a CSV file."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Input RGB CSV (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output PNG (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args(argv)

    try:
        saved = plot_rgb(args.input, args.output)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"saved plot to {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
