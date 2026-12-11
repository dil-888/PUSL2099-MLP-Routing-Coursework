import copy

import numpy as np
import pytest
import torch

from src.benchmark import (
    ROUTE_COLUMNS,
    SUMMARY_COLUMNS,
    TRAINING_COLUMNS,
    create_data_loaders,
    run_benchmark,
    save_benchmark_results,
)
from src.config import CONFIG


@pytest.fixture
def benchmark_inputs():
    matrix = np.ones((100, 100), dtype=np.float64)
    np.fill_diagonal(matrix, 0)
    normalized = matrix.astype(np.float32)

    features = []
    targets = []
    for current_city, target_city in ((0, 1), (1, 2)):
        feature = np.zeros(400, dtype=np.float32)
        feature[current_city] = 1
        feature[100] = 1
        feature[100 + current_city] = 1
        feature[200:300] = normalized[current_city]
        feature[300] = 1
        features.append(feature)
        targets.append(target_city)

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(targets, dtype=np.int64)
    datasets = {name: (x.copy(), y.copy()) for name in ("train", "val", "test")}
    route = list(range(100)) + [0]
    config = copy.deepcopy(CONFIG)
    config["epochs"] = 1
    config["batch_size"] = 2
    config["device"] = "cpu"
    return matrix, normalized, datasets, [route], config


def test_data_loaders_follow_shared_batch_contract(benchmark_inputs):
    _, _, datasets, _, config = benchmark_inputs
    loaders = create_data_loaders(datasets, batch_size=2, seed=42)
    features, targets = next(iter(loaders["train"]))

    assert features.shape == (2, 400)
    assert features.dtype == torch.float32
    assert targets.shape == (2,)
    assert targets.dtype == torch.long
    assert len(next(iter(loaders["val"]))) == 2


def test_data_loaders_repeat_training_order(benchmark_inputs):
    _, _, datasets, _, _ = benchmark_inputs
    first = create_data_loaders(datasets, batch_size=1, seed=17)
    second = create_data_loaders(datasets, batch_size=1, seed=17)

    first_order = torch.cat([targets for _, targets in first["train"]])
    second_order = torch.cat([targets for _, targets in second["train"]])
    assert torch.equal(first_order, second_order)


def test_benchmark_records_all_optimizer_results(benchmark_inputs):
    results = run_benchmark(*benchmark_inputs)

    assert len(results["training_history"]) == 5
    assert all(tuple(row) == TRAINING_COLUMNS for row in results["training_history"])
    assert len(results["benchmark_summary"]) == 5
    assert all(tuple(row) == SUMMARY_COLUMNS for row in results["benchmark_summary"])
    assert len(results["route_evaluation"]) == 5
    assert all(tuple(row) == ROUTE_COLUMNS for row in results["route_evaluation"])
    assert all(row["status"] == "success" for row in results["benchmark_summary"])
    assert all(row["total_routes"] == 1 for row in results["benchmark_summary"])
    assert results["experiment_config"]["resolved_device"] == "cpu"


def test_benchmark_rejects_a_visited_target(benchmark_inputs):
    matrix, normalized, datasets, routes, config = benchmark_inputs
    invalid_datasets = copy.deepcopy(datasets)
    invalid_datasets["train"][1][0] = 0

    with pytest.raises(ValueError, match="unvisited"):
        run_benchmark(matrix, normalized, invalid_datasets, routes, config)


def test_save_benchmark_results_writes_agreed_files(benchmark_inputs, tmp_path):
    results = run_benchmark(*benchmark_inputs)
    save_benchmark_results(results, str(tmp_path))

    assert (tmp_path / "training_history.csv").is_file()
    assert (tmp_path / "benchmark_summary.csv").is_file()
    assert (tmp_path / "route_evaluation.csv").is_file()
    assert (tmp_path / "experiment_config.json").is_file()
