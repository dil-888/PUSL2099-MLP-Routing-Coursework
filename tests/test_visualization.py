import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from src.visualization import (
    generate_all_plots,
    plot_accuracy_comparison,
    plot_route_distance_comparison,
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

    generate_all_plots(str(tmp_path))

    figure_dir = tmp_path / "figures"
    assert len(list(figure_dir.glob("*.png"))) == 6


def test_generate_all_plots_requires_saved_results(tmp_path):
    with pytest.raises(FileNotFoundError):
        generate_all_plots(str(tmp_path))
