import copy
from pathlib import Path

import numpy as np
import pytest
import torch

import src.benchmark as benchmark
from src.config import CONFIG
from src.data_loader import load_distance_matrix
from src.loss import calculate_loss, mask_visited_logits
from src.mlp_model import MLPModel
from src.optimizers import create_optimizer
from src.preprocessing import normalize_distance_matrix, validate_distance_matrix
from src.routing import (
    generate_reference_routes,
    generate_training_data,
    split_routes,
)
from src.trainer import evaluate_model, train_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def single_threaded_torch():
    previous_thread_count = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous_thread_count)


@pytest.fixture(scope="module")
def actual_routing_data():
    distance_matrix = load_distance_matrix(
        str(PROJECT_ROOT / "data" / "tsp_data_100_distance_matrix.csv")
    )
    validate_distance_matrix(distance_matrix)
    normalized_matrix = normalize_distance_matrix(distance_matrix)
    reference_routes = generate_reference_routes(distance_matrix)

    train_routes, val_routes, test_routes = split_routes(
        reference_routes,
        train_ratio=CONFIG["train_ratio"],
        val_ratio=CONFIG["val_ratio"],
        seed=CONFIG["random_seed"],
    )

    datasets = {
        split_name: generate_training_data(routes, normalized_matrix)
        for split_name, routes in (
            ("train", train_routes),
            ("val", val_routes),
            ("test", test_routes),
        )
    }

    return {
        "distance_matrix": distance_matrix,
        "normalized_matrix": normalized_matrix,
        "routes": {
            "train": train_routes,
            "val": val_routes,
            "test": test_routes,
        },
        "datasets": datasets,
    }


def _small_datasets(datasets, samples_per_split=8):
    return {
        name: (features[:samples_per_split].copy(), targets[:samples_per_split].copy())
        for name, (features, targets) in datasets.items()
    }


def _feature_rows(features):
    return {row.tobytes() for row in np.ascontiguousarray(features)}


def test_member1_generated_splits_follow_dataloader_contract(
    actual_routing_data,
):
    datasets = actual_routing_data["datasets"]
    loaders = benchmark.create_data_loaders(
        datasets,
        batch_size=512,
        seed=CONFIG["random_seed"],
    )

    assert set(loaders) == {"train", "val", "test"}

    for split_name, loader in loaders.items():
        features, targets = next(iter(loader))
        assert features.ndim == 2
        assert features.shape[1] == 400
        assert features.dtype == torch.float32
        assert targets.ndim == 1
        assert targets.shape[0] == features.shape[0]
        assert targets.dtype == torch.long

        visited = features[:, 100:200].bool()
        assert not visited.gather(1, targets.unsqueeze(1)).any().item()
        assert len(loader.dataset) == len(datasets[split_name][1])

    train_batch_sizes = [len(targets) for _, targets in loaders["train"]]
    assert sum(train_batch_sizes) == len(datasets["train"][1])
    assert train_batch_sizes[-1] < loaders["train"].batch_size


def test_member2_model_loss_and_mask_work_with_member3_trainer(
    actual_routing_data,
    single_threaded_torch,
):
    features_array, targets_array = actual_routing_data["datasets"]["train"]
    features = torch.from_numpy(features_array[:8].copy())
    targets = torch.from_numpy(targets_array[:8].copy())
    visited_mask = features[:, 100:200].bool()

    torch.manual_seed(17)
    model = MLPModel()
    logits = model(features)
    masked_logits = mask_visited_logits(logits, visited_mask)
    loss = calculate_loss(logits, targets, visited_mask)

    assert logits.shape == (8, 100)
    assert torch.isneginf(masked_logits[visited_mask]).all().item()
    assert torch.isfinite(loss).item()
    loss.backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
    )

    train_loader = benchmark.create_data_loaders(
        {
            "train": (features_array[:8], targets_array[:8]),
            "val": (features_array[8:16], targets_array[8:16]),
            "test": (features_array[16:24], targets_array[16:24]),
        },
        batch_size=4,
        seed=CONFIG["random_seed"],
    )
    optimizer = create_optimizer("adam", model, 0.001)
    history = train_model(
        model,
        optimizer,
        train_loader["train"],
        train_loader["val"],
        epochs=1,
    )
    evaluation = evaluate_model(model, train_loader["test"])

    assert len(history["train_loss"]) == 1
    assert len(history["val_loss"]) == 1
    assert np.isfinite(history["train_loss"]).all()
    assert np.isfinite(history["val_loss"]).all()
    assert np.isfinite(evaluation["loss"])
    assert 0 <= evaluation["accuracy"] <= 1


@pytest.mark.parametrize(
    "optimizer_name",
    ["sgd", "sgd_momentum", "adam", "rmsprop", "adagrad"],
)
def test_member3_all_optimizers_train_and_evaluate_with_shared_trainer(
    optimizer_name,
    actual_routing_data,
    single_threaded_torch,
):
    features, targets = actual_routing_data["datasets"]["train"]
    torch.manual_seed(29)
    model = MLPModel()
    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = create_optimizer(optimizer_name, model, 0.001)

    training_data = {
        "train": (features[:8].copy(), targets[:8].copy()),
        "val": (features[8:12].copy(), targets[8:12].copy()),
        "test": (features[12:16].copy(), targets[12:16].copy()),
    }
    loaders = benchmark.create_data_loaders(
        training_data,
        batch_size=4,
        seed=CONFIG["random_seed"],
    )

    history = train_model(
        model,
        optimizer,
        loaders["train"],
        loaders["val"],
        epochs=1,
    )
    metrics = evaluate_model(model, loaders["test"])

    assert all(len(values) == 1 for values in history.values())
    assert np.isfinite(history["train_loss"]).all()
    assert np.isfinite(history["val_loss"]).all()
    assert any(
        not torch.equal(before, after.detach())
        for before, after in zip(parameters_before, model.parameters())
    )
    assert np.isfinite(metrics["loss"])
    assert 0 <= metrics["accuracy"] <= 1


def test_member4_benchmark_accepts_actual_integrated_components(
    actual_routing_data,
    monkeypatch,
    single_threaded_torch,
):
    actual_datasets = actual_routing_data["datasets"]
    held_out_rows = _feature_rows(actual_datasets["test"][0])
    assert _feature_rows(actual_datasets["train"][0]).isdisjoint(held_out_rows)
    assert _feature_rows(actual_datasets["val"][0]).isdisjoint(held_out_rows)

    datasets = _small_datasets(actual_datasets)
    config = copy.deepcopy(CONFIG)
    config["epochs"] = 1
    config["batch_size"] = 4
    config["device"] = "cpu"
    config["learning_rate_selection_protocol"] = "configured baseline; no tuning"

    actual_train = benchmark.train_model
    actual_evaluate = benchmark.evaluate_model
    loader_sets = []
    evaluation_loaders = []
    call_order = []

    def observe_train(model, optimizer, train_loader, val_loader, epochs):
        loader_sets.append((train_loader.dataset, val_loader.dataset))
        call_order.append("train")
        return actual_train(model, optimizer, train_loader, val_loader, epochs)

    def observe_evaluate(model, data_loader):
        evaluation_loaders.append(data_loader.dataset)
        call_order.append("test_evaluation")
        return actual_evaluate(model, data_loader)

    monkeypatch.setattr(benchmark, "train_model", observe_train)
    monkeypatch.setattr(benchmark, "evaluate_model", observe_evaluate)

    results = benchmark.run_benchmark(
        actual_routing_data["distance_matrix"],
        actual_routing_data["normalized_matrix"],
        datasets,
        actual_routing_data["routes"]["test"][:1],
        config,
    )

    assert set(results) == {
        "training_history",
        "benchmark_summary",
        "route_evaluation",
        "experiment_config",
    }
    assert len(results["training_history"]) == 5
    assert len(results["benchmark_summary"]) == 5
    assert len(results["route_evaluation"]) == 5
    assert all(row["status"] == "success" for row in results["benchmark_summary"])
    assert all(row["total_routes"] == 1 for row in results["benchmark_summary"])
    for row in results["benchmark_summary"]:
        assert np.isfinite(row["test_accuracy"])
        assert 0 <= row["test_accuracy"] <= 1
        assert np.isfinite(row["test_loss"]) and row["test_loss"] >= 0
        assert np.isfinite(row["final_train_loss"])
        assert np.isfinite(row["mean_epoch_time"])
        assert np.isfinite(row["total_training_time"])
        assert 0 <= row["route_validity_rate"] <= 1
        assert 0 <= row["valid_routes"] <= row["total_routes"]
        assert row["route_validity_rate"] == pytest.approx(
            row["valid_routes"] / row["total_routes"]
        )
    assert all(
        tuple(row) == benchmark.TRAINING_COLUMNS
        for row in results["training_history"]
    )
    assert all(
        tuple(row) == benchmark.SUMMARY_COLUMNS
        for row in results["benchmark_summary"]
    )
    assert all(
        tuple(row) == benchmark.ROUTE_COLUMNS
        for row in results["route_evaluation"]
    )

    assert call_order == ["train", "test_evaluation"] * 5
    assert len(loader_sets) == len(evaluation_loaders) == 5
    for (train_dataset, val_dataset), test_dataset in zip(
        loader_sets, evaluation_loaders
    ):
        assert train_dataset is not val_dataset
        assert train_dataset is not test_dataset
        assert val_dataset is not test_dataset

    assert (
        results["experiment_config"]["learning_rate_selection_protocol"]
        == "configured baseline; no tuning"
    )


def test_pipeline_smoke_writes_only_to_temporary_results(
    tmp_path,
    single_threaded_torch,
):
    from src.main import run_pipeline

    config = copy.deepcopy(CONFIG)
    config["epochs"] = 1
    config["batch_size"] = 4096
    config["results_dir"] = str(tmp_path / "integration-results")

    results = run_pipeline(config)
    output_dir = Path(config["results_dir"])

    assert all(row["status"] == "success" for row in results["benchmark_summary"])
    assert len(results["training_history"]) == len(CONFIG["optimizers"])
    assert results["experiment_config"]["dataset_split_counts"]
    assert (output_dir / "training_history.csv").is_file()
    assert (output_dir / "benchmark_summary.csv").is_file()
    assert (output_dir / "route_evaluation.csv").is_file()
    assert (output_dir / "experiment_config.json").is_file()
    assert all((output_dir / "figures" / name).is_file() for name in (
        "accuracy_comparison.png",
        "loss_comparison.png",
        "execution_time_comparison.png",
        "test_accuracy_comparison.png",
        "route_distance_comparison.png",
        "route_validity_comparison.png",
    ))
