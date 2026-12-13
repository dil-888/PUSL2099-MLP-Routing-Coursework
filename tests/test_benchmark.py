import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src import benchmark as benchmark_module
from src.benchmark import (
    ROUTE_COLUMNS,
    SUMMARY_COLUMNS,
    TRAINING_COLUMNS,
    create_data_loaders,
    run_benchmark,
    save_benchmark_results,
)
from src.config import CONFIG
from src.mlp_model import MLPModel
from src.trainer import evaluate_model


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
    commit_id = results["experiment_config"]["git_commit_id"]
    worktree_dirty = results["experiment_config"]["git_worktree_dirty"]
    assert commit_id is None or (
        len(commit_id) == 40 and all(c in "0123456789abcdef" for c in commit_id)
    )
    assert worktree_dirty is None or isinstance(worktree_dirty, bool)


def test_git_provenance_degrades_when_git_is_unavailable(monkeypatch):
    def fail_to_find_git(*args, **kwargs):
        raise FileNotFoundError("git is unavailable")

    monkeypatch.setattr(benchmark_module.subprocess, "run", fail_to_find_git)

    assert benchmark_module._git_provenance() == {
        "git_commit_id": None,
        "git_worktree_dirty": None,
    }


def test_benchmark_rejects_a_visited_target(benchmark_inputs):
    matrix, normalized, datasets, routes, config = benchmark_inputs
    invalid_datasets = copy.deepcopy(datasets)
    invalid_datasets["train"][1][0] = 0

    with pytest.raises(ValueError, match="unvisited"):
        run_benchmark(matrix, normalized, invalid_datasets, routes, config)


def test_save_benchmark_results_writes_agreed_files(benchmark_inputs, tmp_path):
    results = run_benchmark(*benchmark_inputs)
    save_benchmark_results(results, str(tmp_path))

    history_path = tmp_path / "training_history.csv"
    summary_path = tmp_path / "benchmark_summary.csv"
    routes_path = tmp_path / "route_evaluation.csv"
    config_path = tmp_path / "experiment_config.json"
    assert history_path.is_file()
    assert summary_path.is_file()
    assert routes_path.is_file()
    assert config_path.is_file()

    history = pd.read_csv(history_path)
    summary = pd.read_csv(summary_path)
    routes = pd.read_csv(routes_path)
    saved_config = json.loads(config_path.read_text(encoding="utf-8"))
    assert tuple(history.columns) == TRAINING_COLUMNS
    assert tuple(summary.columns) == SUMMARY_COLUMNS
    assert tuple(routes.columns) == ROUTE_COLUMNS
    assert history["epoch"].tolist() == [1] * 5
    assert pd.api.types.is_integer_dtype(history["epoch"])
    assert summary["optimizer"].tolist() == list(benchmark_module.OPTIMIZERS)
    assert routes["optimizer"].tolist() == list(benchmark_module.OPTIMIZERS)
    assert pd.api.types.is_integer_dtype(routes["start_city"])
    assert pd.api.types.is_integer_dtype(summary["total_routes"])
    assert np.isfinite(summary["test_accuracy"].to_numpy(dtype=float)).all()
    assert saved_config["learning_rate_scheduling"] == {"enabled": False}
    assert saved_config == benchmark_module._serializable_config(
        results["experiment_config"]
    )


def test_test_evaluation_does_not_modify_model_parameters(benchmark_inputs):
    _, _, datasets, _, config = benchmark_inputs
    loaders = create_data_loaders(datasets, batch_size=config["batch_size"])
    model = MLPModel()
    model.train()
    initial_state = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }

    metrics = evaluate_model(model, loaders["test"])

    assert 0 <= metrics["accuracy"] <= 1
    assert np.isfinite(metrics["loss"])
    assert model.training is True
    assert all(
        torch.equal(initial_state[name], value)
        for name, value in model.state_dict().items()
    )


def test_mock_benchmark_checks_fair_runs_and_route_aggregation(
    monkeypatch, benchmark_inputs
):
    matrix, normalized, datasets, _, config = benchmark_inputs
    datasets = dict(datasets)
    datasets["test"] = (
        datasets["test"][0].copy(),
        np.array([8, 9], dtype=np.int64),
    )
    test_routes = [
        list(range(start_city, 100)) + list(range(start_city)) + [start_city]
        for start_city in range(4)
    ]
    optimizer_names = []
    training_records = []
    evaluated_loaders = []

    def mock_create_optimizer(name, model, learning_rate, optimizer_params):
        optimizer_names.append(name)
        return object()

    def mock_train_model(model, optimizer, train_loader, val_loader, epochs):
        features, targets = next(iter(train_loader))
        training_records.append(
            {
                "state": {
                    name: value.detach().clone()
                    for name, value in model.state_dict().items()
                },
                "model_id": id(model),
                "epochs": epochs,
                "train_batch_size": train_loader.batch_size,
                "val_batch_size": val_loader.batch_size,
                "order": tuple(
                    int(target.item())
                    for _, batch_targets in train_loader
                    for target in batch_targets
                ),
                "optimizer": optimizer,
                "features": features,
                "targets": targets,
                "train_loader": train_loader,
                "val_loader": val_loader,
            }
        )
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(1.0)
        return {
            "train_loss": [2.0],
            "train_accuracy": [0.5],
            "val_loss": [2.1],
            "val_accuracy": [0.4],
            "epoch_time": [0.1],
        }

    def mock_evaluate_model(model, data_loader):
        evaluated_loaders.append(data_loader)
        return {"accuracy": 0.5, "loss": 1.5}

    def mock_predict_route(predictor, normalized_matrix, start_city):
        if start_city == 2:
            raise ValueError("mock route prediction failed")
        return test_routes[start_city]

    def mock_evaluate_route(distance_matrix, predicted_route, reference_route):
        start_city = reference_route[0]
        if start_city == 1:
            return {
                "is_valid": False,
                "predicted_distance": None,
                "reference_distance": 100.0,
                "distance_gap": None,
                "relative_gap_percent": None,
            }
        if start_city == 0:
            distance, gap = 120.0, 20.0
        else:
            distance, gap = 80.0, -20.0
        return {
            "is_valid": True,
            "predicted_distance": distance,
            "reference_distance": 100.0,
            "distance_gap": gap,
            "relative_gap_percent": gap,
        }

    monkeypatch.setattr(benchmark_module, "create_optimizer", mock_create_optimizer)
    monkeypatch.setattr(benchmark_module, "train_model", mock_train_model)
    monkeypatch.setattr(benchmark_module, "evaluate_model", mock_evaluate_model)
    monkeypatch.setattr(benchmark_module, "predict_route", mock_predict_route)
    monkeypatch.setattr(benchmark_module, "evaluate_route", mock_evaluate_route)

    results = run_benchmark(matrix, normalized, datasets, test_routes, config)

    assert optimizer_names == list(benchmark_module.OPTIMIZERS) * 2
    assert len(training_records) == len(benchmark_module.OPTIMIZERS)
    assert len({record["model_id"] for record in training_records}) == 5
    assert len({id(record["optimizer"]) for record in training_records}) == 5
    assert all(record["features"].shape == (2, 400) for record in training_records)
    assert all(record["features"].dtype == torch.float32 for record in training_records)
    assert all(record["targets"].dtype == torch.long for record in training_records)
    assert all(
        record["epochs"] == config["epochs"] for record in training_records
    )
    assert all(
        record["train_batch_size"] == config["batch_size"]
        for record in training_records
    )
    assert all(
        record["val_batch_size"] == config["batch_size"]
        for record in training_records
    )
    assert all(record["train_loader"] is not record["val_loader"] for record in training_records)
    assert len(evaluated_loaders) == 5
    assert all(
        loader is not record["train_loader"]
        and loader is not record["val_loader"]
        for loader, record in zip(evaluated_loaders, training_records)
    )
    assert all(
        torch.equal(
            torch.cat([targets for _, targets in loader]),
            torch.tensor([8, 9], dtype=torch.long),
        )
        for loader in evaluated_loaders
    )

    initial_state = training_records[0]["state"]
    for record in training_records[1:]:
        assert record["order"] == training_records[0]["order"]
        assert all(
            torch.equal(initial_state[name], value)
            for name, value in record["state"].items()
        )

    assert len(results["route_evaluation"]) == 20
    assert len(results["experiment_config"]["route_failures"]) == 5
    assert results["experiment_config"]["failures"] == []
    for row in results["benchmark_summary"]:
        assert row["status"] == "success"
        assert row["route_validity_rate"] == 0.5
        assert row["valid_routes"] == 2
        assert row["mean_route_distance"] == 100.0
        assert row["mean_relative_gap"] == 0.0
        assert row["relative_gap_count"] == 2


def test_failed_optimizer_is_recorded_and_remaining_runs_continue(
    monkeypatch, benchmark_inputs
):
    matrix, normalized, datasets, routes, config = benchmark_inputs
    calls = []

    def mock_create_optimizer(name, model, learning_rate, optimizer_params):
        return name

    def mock_train_model(model, optimizer, train_loader, val_loader, epochs):
        calls.append(
            (optimizer, epochs, train_loader.batch_size, val_loader.batch_size)
        )
        if optimizer == "sgd":
            raise RuntimeError("synthetic training failure")
        return {
            "train_loss": [2.0],
            "train_accuracy": [0.5],
            "val_loss": [2.1],
            "val_accuracy": [0.4],
            "epoch_time": [0.1],
        }

    def mock_evaluate_model(model, data_loader):
        return {"accuracy": 0.5, "loss": 1.5}

    def mock_evaluate_route(distance_matrix, predicted_route, reference_route):
        return {
            "is_valid": True,
            "predicted_distance": 100.0,
            "reference_distance": 100.0,
            "distance_gap": 0.0,
            "relative_gap_percent": 0.0,
        }

    monkeypatch.setattr(benchmark_module, "create_optimizer", mock_create_optimizer)
    monkeypatch.setattr(benchmark_module, "train_model", mock_train_model)
    monkeypatch.setattr(benchmark_module, "evaluate_model", mock_evaluate_model)
    monkeypatch.setattr(
        benchmark_module, "predict_route", lambda predictor, norm, start: routes[0]
    )
    monkeypatch.setattr(benchmark_module, "evaluate_route", mock_evaluate_route)

    results = run_benchmark(matrix, normalized, datasets, routes, config)

    summaries = results["benchmark_summary"]
    assert [row["optimizer"] for row in summaries] == list(benchmark_module.OPTIMIZERS)
    assert summaries[0]["status"] == "failed"
    assert summaries[0]["error_message"] == "RuntimeError: synthetic training failure"
    assert all(row["status"] == "success" for row in summaries[1:])
    assert results["experiment_config"]["failures"] == [
        {
            "optimizer": "sgd",
            "error": "RuntimeError: synthetic training failure",
        }
    ]
    assert len(results["training_history"]) == 4
    assert len(results["route_evaluation"]) == 4
    assert len(calls) == len(benchmark_module.OPTIMIZERS)
    assert all(
        epochs == config["epochs"]
        and train_batch_size == config["batch_size"]
        and val_batch_size == config["batch_size"]
        for _, epochs, train_batch_size, val_batch_size in calls
    )
