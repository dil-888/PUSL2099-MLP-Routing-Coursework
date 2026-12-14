"""Checks for the saved Member 3 final experiment outputs."""

import csv
import json
import math
import struct
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results" / "member3_final"
OPTIMIZERS = ("sgd", "sgd_momentum", "adam", "rmsprop", "adagrad")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def test_final_experiment_configuration_and_saved_outputs():
    with (RESULTS_DIR / "experiment_config.json").open(
        "r", encoding="utf-8"
    ) as config_file:
        config = json.load(config_file)

    assert config["experiment_status"].startswith("FINAL")
    assert config["results_dir"] == "results/member3_final"
    assert config["epochs"] == 100
    assert config["batch_size"] == 32
    assert config["random_seed"] == 42
    assert "test data is used only for final evaluation" in config[
        "learning_rate_selection_protocol"
    ]
    assert "same cloned MLP state" in config["initial_weights"]
    assert "same seeded DataLoader generator" in config["training_batch_order"]
    params = config["optimizer_params"]
    assert params["sgd"]["lr"] == 0.01
    assert params["sgd_momentum"]["lr"] == 0.01
    assert params["sgd_momentum"]["momentum"] == 0.9
    assert params["adam"]["lr"] == 0.0001
    assert params["adam"]["betas"] == [0.9, 0.999]
    assert params["rmsprop"]["lr"] == 0.0001
    assert params["rmsprop"]["alpha"] == 0.9
    assert params["adagrad"]["lr"] == 0.01
    assert params["adagrad"]["initial_accumulator_value"] == 0.0
    assert config["dataset_split_counts"]["train"]["samples"] == 6930
    assert config["dataset_split_counts"]["val"]["samples"] == 1485
    assert config["dataset_split_counts"]["test"]["samples"] == 1485

    summary = _read_csv(RESULTS_DIR / "benchmark_summary.csv")
    assert [row["optimizer"] for row in summary] == list(OPTIMIZERS)
    assert all(row["status"] == "success" for row in summary)

    for row in summary:
        assert 0 <= float(row["test_accuracy"]) <= 1
        assert math.isfinite(float(row["test_loss"]))
        assert float(row["test_loss"]) >= 0
        route_rate = float(row["route_validity_rate"])
        assert math.isfinite(route_rate)
        assert 0 <= route_rate <= 1

    history = _read_csv(RESULTS_DIR / "training_history.csv")
    assert len(history) == len(OPTIMIZERS) * 100
    for optimizer in OPTIMIZERS:
        rows = [row for row in history if row["optimizer"] == optimizer]
        assert [int(row["epoch"]) for row in rows] == list(range(1, 101))
        for row in rows:
            for name in (
                "train_loss",
                "train_accuracy",
                "val_loss",
                "val_accuracy",
                "epoch_time",
            ):
                assert math.isfinite(float(row[name]))
            assert 0 <= float(row["train_accuracy"]) <= 1
            assert 0 <= float(row["val_accuracy"]) <= 1
            assert float(row["epoch_time"]) >= 0

    routes = _read_csv(RESULTS_DIR / "route_evaluation.csv")
    assert len(routes) == len(OPTIMIZERS) * 15
    assert {row["optimizer"] for row in routes} == set(OPTIMIZERS)
    assert all(row["is_valid"].lower() == "true" for row in routes)
    for row in routes:
        for name in (
            "predicted_distance",
            "reference_distance",
            "distance_gap",
            "relative_gap_percent",
        ):
            assert math.isfinite(float(row[name]))

    figure_dir = RESULTS_DIR / "figures"
    expected_figures = {
        "accuracy_comparison.png",
        "execution_time_comparison.png",
        "loss_comparison.png",
        "route_distance_comparison.png",
        "route_validity_comparison.png",
        "test_accuracy_comparison.png",
    }
    assert {path.name for path in figure_dir.glob("*.png")} == expected_figures
    for figure_path in figure_dir.glob("*.png"):
        image_bytes = figure_path.read_bytes()
        assert image_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert image_bytes[12:16] == b"IHDR"
        width, height = struct.unpack(">II", image_bytes[16:24])
        assert width > 0 and height > 0
