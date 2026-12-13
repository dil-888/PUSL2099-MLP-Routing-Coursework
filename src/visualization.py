"""Plots generated from saved optimizer benchmark results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OPTIMIZER_LABELS = {
    "sgd": "SGD",
    "sgd_momentum": "SGD + Momentum",
    "adam": "Adam",
    "rmsprop": "RMSprop",
    "adagrad": "AdaGrad",
}
OPTIMIZER_COLORS = {
    "sgd": "#0072B2",
    "sgd_momentum": "#E69F00",
    "adam": "#009E73",
    "rmsprop": "#D55E00",
    "adagrad": "#CC79A7",
}


def _optimizer_label(name: object) -> str:
    value = str(name)
    return OPTIMIZER_LABELS.get(value.lower(), value)


def _optimizer_color(name: object) -> str:
    return OPTIMIZER_COLORS.get(str(name).lower(), "#666666")


def _require_columns(frame: pd.DataFrame, required: tuple[str, ...]) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Plot input must be a pandas DataFrame.")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}.")
    if frame.empty:
        raise ValueError("Cannot plot an empty result table.")


def _save_line_plot(
    frame: pd.DataFrame,
    value_column: str,
    ylabel: str,
    title: str,
    filename: str,
    output_dir: str,
    value_multiplier: float = 1.0,
) -> None:
    _require_columns(frame, ("optimizer", "epoch", value_column))
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for optimizer, rows in frame.groupby("optimizer", sort=False):
        rows = rows.sort_values("epoch")
        values = pd.to_numeric(rows[value_column], errors="coerce") * value_multiplier
        label = _optimizer_label(optimizer)
        if np.isfinite(values.to_numpy(dtype=float)).any():
            axis.plot(
                rows["epoch"],
                values,
                marker="o",
                markersize=3,
                color=_optimizer_color(optimizer),
                label=label,
            )
        else:
            axis.plot(
                [],
                [],
                color=_optimizer_color(optimizer),
                label=f"{label} (Unavailable)",
            )
    axis.set_title(title)
    axis.set_xlabel("Epoch")
    axis.set_ylabel(ylabel)
    if value_multiplier == 100.0:
        axis.set_ylim(0, 100)
    axis.grid(True, alpha=0.25)
    axis.legend(title="Optimizer")
    _save_figure(figure, filename, output_dir)


def _save_bar_plot(
    frame: pd.DataFrame,
    value_column: str,
    ylabel: str,
    title: str,
    filename: str,
    output_dir: str,
    reference_value: float | None = None,
    reference_label: str | None = None,
    value_multiplier: float = 1.0,
) -> None:
    _require_columns(frame, ("optimizer", value_column))
    rows = frame[["optimizer", value_column]].copy()
    rows[value_column] = (
        pd.to_numeric(rows[value_column], errors="coerce") * value_multiplier
    )
    labels = rows["optimizer"].map(_optimizer_label).tolist()
    values = rows[value_column].to_numpy(dtype=float)
    positions = np.arange(len(rows))
    figure, axis = plt.subplots(figsize=(9, 5.5))
    available = np.isfinite(values)
    bar_colors = [
        _optimizer_color(name)
        for name, is_available in zip(rows["optimizer"], available)
        if is_available
    ]
    axis.bar(positions[available], values[available], color=bar_colors)
    for position, value in zip(positions, values):
        if not np.isfinite(value):
            axis.text(
                position,
                0.02,
                "Unavailable",
                ha="center",
                va="bottom",
                rotation=90,
            )
    axis.set_xticks(positions, labels, rotation=20, ha="right")
    axis.set_ylabel(ylabel)
    if value_multiplier == 100.0:
        axis.set_ylim(0, 100)
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    if reference_value is not None and np.isfinite(reference_value):
        axis.axhline(
            reference_value,
            color="#333333",
            linestyle="--",
            linewidth=1.5,
            label=reference_label or "Reference distance",
        )
        axis.legend()
    _save_figure(figure, filename, output_dir)


def _save_figure(figure, filename: str, output_dir: str) -> None:
    try:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        figure.tight_layout()
        figure.savefig(destination / filename, dpi=160, bbox_inches="tight")
    except OSError:
        raise
    finally:
        plt.close(figure)


def plot_accuracy_comparison(history_df: pd.DataFrame, output_dir: str) -> None:
    """Plot validation accuracy against epoch for each optimizer."""

    _save_line_plot(
        history_df,
        "val_accuracy",
        "Validation accuracy (%)",
        "Validation Accuracy by Epoch",
        "accuracy_comparison.png",
        output_dir,
        value_multiplier=100.0,
    )


def plot_loss_comparison(history_df: pd.DataFrame, output_dir: str) -> None:
    """Plot training loss against epoch for each optimizer."""

    _save_line_plot(
        history_df,
        "train_loss",
        "Training loss",
        "Training Loss by Epoch",
        "loss_comparison.png",
        output_dir,
    )


def plot_execution_time_comparison(summary_df: pd.DataFrame, output_dir: str) -> None:
    """Compare mean training time per epoch."""

    _save_bar_plot(
        summary_df,
        "mean_epoch_time",
        "Mean training time per epoch (seconds)",
        "Mean Epoch Training Time by Optimizer",
        "execution_time_comparison.png",
        output_dir,
    )


def plot_test_accuracy_comparison(summary_df: pd.DataFrame, output_dir: str) -> None:
    """Compare masked next-city accuracy on the held-out test split."""

    _save_bar_plot(
        summary_df,
        "test_accuracy",
        "Test accuracy (%)",
        "Final Test Accuracy by Optimizer",
        "test_accuracy_comparison.png",
        output_dir,
        value_multiplier=100.0,
    )


def plot_route_distance_comparison(
    summary_df: pd.DataFrame,
    output_dir: str,
    reference_distance: float | None = None,
) -> None:
    """Compare mean predicted route distance in the source matrix units."""

    _save_bar_plot(
        summary_df,
        "mean_route_distance",
        "Mean route distance (source matrix units)",
        "Mean Predicted Route Distance by Optimizer",
        "route_distance_comparison.png",
        output_dir,
        reference_value=reference_distance,
        reference_label="Mean reference route distance",
    )


def plot_route_validity_comparison(summary_df: pd.DataFrame, output_dir: str) -> None:
    """Compare the fraction of valid predicted routes."""

    _save_bar_plot(
        summary_df,
        "route_validity_rate",
        "Valid routes (%)",
        "Route Validity by Optimizer",
        "route_validity_comparison.png",
        output_dir,
        value_multiplier=100.0,
    )


def generate_all_plots(results_dir: str = "results") -> None:
    """Load saved benchmark CSV files and write all six agreed figures."""

    root = Path(results_dir)
    history_path = root / "training_history.csv"
    summary_path = root / "benchmark_summary.csv"
    route_path = root / "route_evaluation.csv"
    for file_path in (history_path, summary_path, route_path):
        if not file_path.is_file():
            raise FileNotFoundError(file_path)
    history = pd.read_csv(history_path)
    summary = pd.read_csv(summary_path)
    routes = pd.read_csv(route_path)
    _require_columns(routes, ("is_valid", "reference_distance"))
    valid_routes = routes["is_valid"].astype("string").str.lower().isin(("true", "1"))
    reference_distances = pd.to_numeric(
        routes.loc[valid_routes, "reference_distance"], errors="coerce"
    )
    reference_distances = reference_distances[np.isfinite(reference_distances)]
    reference_distance = (
        float(reference_distances.mean()) if not reference_distances.empty else None
    )
    output_dir = root / "figures"
    plot_accuracy_comparison(history, str(output_dir))
    plot_loss_comparison(history, str(output_dir))
    plot_execution_time_comparison(summary, str(output_dir))
    plot_test_accuracy_comparison(summary, str(output_dir))
    plot_route_distance_comparison(
        summary, str(output_dir), reference_distance=reference_distance
    )
    plot_route_validity_comparison(summary, str(output_dir))
