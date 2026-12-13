import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src import visualization
from src.visualization import (
    generate_all_plots,
    plot_accuracy_comparison,
    plot_route_distance_comparison,
    plot_test_accuracy_comparison,
    plot_route_validity_comparison,
)


def test_plot_functions_save_figures_and_show_unavailable_values(tmp_path):
    history = pd.DataFrame(
        {
            "optimizer": ["sgd", "sgd_momentum"],
            "epoch": [1, 1],
            "val_accuracy": [0.4, 0.5],
        }
    )
    summary = pd.DataFrame(
        {"optimizer": ["sgd", "adam"], "mean_route_distance": [120.0, float("nan")]}
    )

    plot_accuracy_comparison(history, str(tmp_path))
    plot_route_distance_comparison(summary, str(tmp_path))

    assert (tmp_path / "accuracy_comparison.png").is_file()
    assert (tmp_path / "route_distance_comparison.png").is_file()


def test_plot_rejects_missing_columns(tmp_path):
    with pytest.raises(ValueError, match="Missing required columns"):
        plot_accuracy_comparison(pd.DataFrame({"epoch": [1]}), str(tmp_path))


def test_generate_all_plots_reads_saved_csvs(tmp_path):
    pd.DataFrame(
        {
            "optimizer": ["sgd"],
            "epoch": [1],
            "val_accuracy": [0.5],
            "train_loss": [1.2],
        }
    ).to_csv(tmp_path / "training_history.csv", index=False)
    pd.DataFrame(
        {
            "optimizer": ["sgd"],
            "mean_epoch_time": [0.1],
            "test_accuracy": [0.5],
            "mean_route_distance": [120.0],
            "route_validity_rate": [1.0],
        }
    ).to_csv(tmp_path / "benchmark_summary.csv", index=False)
    pd.DataFrame(
        {
            "optimizer": ["sgd"],
            "is_valid": [True],
            "reference_distance": [100.0],
        }
    ).to_csv(tmp_path / "route_evaluation.csv", index=False)

    generate_all_plots(str(tmp_path))

    figure_dir = tmp_path / "figures"
    assert len(list(figure_dir.glob("*.png"))) == 6


def test_generated_route_distance_plot_includes_mean_valid_reference(
    monkeypatch, tmp_path
):
    figures = []
    monkeypatch.setattr(
        visualization,
        "_save_figure",
        lambda figure, filename, output_dir: figures.append((filename, figure)),
    )
    pd.DataFrame(
        {
            "optimizer": ["sgd"],
            "epoch": [1],
            "val_accuracy": [0.5],
            "train_loss": [1.2],
        }
    ).to_csv(tmp_path / "training_history.csv", index=False)
    pd.DataFrame(
        {
            "optimizer": ["sgd"],
            "mean_epoch_time": [0.1],
            "test_accuracy": [0.5],
            "mean_route_distance": [120.0],
            "route_validity_rate": [1.0],
        }
    ).to_csv(tmp_path / "benchmark_summary.csv", index=False)
    pd.DataFrame(
        {
            "optimizer": ["sgd", "sgd", "sgd"],
            "is_valid": [True, True, False],
            "reference_distance": [100.0, 200.0, 1000.0],
        }
    ).to_csv(tmp_path / "route_evaluation.csv", index=False)

    try:
        generate_all_plots(str(tmp_path))
        _, route_figure = next(
            (name, figure)
            for name, figure in figures
            if name == "route_distance_comparison.png"
        )
        reference_line = route_figure.axes[0].lines[0]
        assert list(reference_line.get_ydata()) == [150.0, 150.0]
        assert reference_line.get_label() == "Mean reference route distance"
    finally:
        for _, figure in figures:
            plt.close(figure)


def test_generate_all_plots_requires_saved_results(tmp_path):
    with pytest.raises(FileNotFoundError):
        generate_all_plots(str(tmp_path))


def test_plots_use_consistent_optimizer_labels_and_colors(monkeypatch, tmp_path):
    figures = []
    monkeypatch.setattr(
        visualization,
        "_save_figure",
        lambda figure, filename, output_dir: figures.append(figure),
    )
    optimizers = ["sgd", "sgd_momentum", "adam", "rmsprop", "adagrad"]
    expected_labels = ["SGD", "SGD + Momentum", "Adam", "RMSprop", "AdaGrad"]
    expected_colors = [visualization.OPTIMIZER_COLORS[name] for name in optimizers]

    history = pd.DataFrame(
        {
            "optimizer": optimizers,
            "epoch": [1] * len(optimizers),
            "val_accuracy": [0.4, 0.5, 0.6, 0.7, 0.8],
        }
    )
    summary = pd.DataFrame(
        {
            "optimizer": optimizers,
            "test_accuracy": [0.4, 0.5, 0.6, 0.7, 0.8],
            "route_validity_rate": [0.2, 0.4, 0.6, 0.8, 1.0],
        }
    )

    try:
        plot_accuracy_comparison(history, str(tmp_path))
        plot_test_accuracy_comparison(summary, str(tmp_path))
        plot_route_validity_comparison(summary, str(tmp_path))

        lines = figures[0].axes[0].lines
        assert [line.get_label() for line in lines] == expected_labels
        assert [line.get_color() for line in lines] == expected_colors
        assert [line.get_ydata()[0] for line in lines] == [40, 50, 60, 70, 80]
        assert figures[0].axes[0].get_ylabel() == "Validation accuracy (%)"

        axis = figures[1].axes[0]
        assert [tick.get_text() for tick in axis.get_xticklabels()] == expected_labels
        assert [bar.get_height() for bar in axis.patches] == [40, 50, 60, 70, 80]
        assert axis.get_ylabel() == "Test accuracy (%)"
        assert [
            matplotlib.colors.to_hex(bar.get_facecolor()) for bar in axis.patches
        ] == [color.lower() for color in expected_colors]

        validity_axis = figures[2].axes[0]
        assert [bar.get_height() for bar in validity_axis.patches] == [20, 40, 60, 80, 100]
        assert validity_axis.get_ylabel() == "Valid routes (%)"
    finally:
        for figure in figures:
            plt.close(figure)


def test_line_plot_marks_optimizer_with_no_finite_values_unavailable(
    monkeypatch, tmp_path
):
    figures = []
    monkeypatch.setattr(
        visualization,
        "_save_figure",
        lambda figure, filename, output_dir: figures.append(figure),
    )
    history = pd.DataFrame(
        {
            "optimizer": ["sgd", "sgd", "adam"],
            "epoch": [1, 2, 1],
            "val_accuracy": [float("nan"), float("nan"), 0.5],
        }
    )

    try:
        plot_accuracy_comparison(history, str(tmp_path))
        legend_labels = [
            text.get_text() for text in figures[0].axes[0].get_legend().get_texts()
        ]
        assert legend_labels == ["SGD (Unavailable)", "Adam"]
    finally:
        for figure in figures:
            plt.close(figure)
