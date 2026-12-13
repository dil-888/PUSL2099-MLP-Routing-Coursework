"""Controlled optimizer benchmarks for the routing MLP."""

from __future__ import annotations

import copy
import json
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.mlp_model import MLPModel, predict_scores
from src.optimizers import create_optimizer
from src.preprocessing import validate_distance_matrix
from src.route_utils import calculate_route_distance, evaluate_route
from src.routing import predict_route
from src.trainer import evaluate_model, train_model


TRAINING_COLUMNS = (
    "optimizer",
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "epoch_time",
)
SUMMARY_COLUMNS = (
    "optimizer",
    "status",
    "error_message",
    "test_accuracy",
    "test_loss",
    "final_train_loss",
    "mean_epoch_time",
    "total_training_time",
    "route_validity_rate",
    "mean_route_distance",
    "mean_relative_gap",
    "total_routes",
    "valid_routes",
    "relative_gap_count",
)
ROUTE_COLUMNS = (
    "optimizer",
    "route_id",
    "start_city",
    "is_valid",
    "predicted_distance",
    "reference_distance",
    "distance_gap",
    "relative_gap_percent",
)
OPTIMIZERS = ("sgd", "sgd_momentum", "adam", "rmsprop", "adagrad")


def _validate_dataset(name: str, split: object) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(split, (tuple, list)) or len(split) != 2:
        raise ValueError(f"{name} must contain (features, targets).")

    features, targets = (np.asarray(value) for value in split)
    if features.ndim != 2 or features.shape[1] != 400 or not len(features):
        raise ValueError(f"{name} features must have non-empty shape (N, 400).")
    if targets.ndim != 1 or len(targets) != len(features):
        raise ValueError(f"{name} targets must have shape (N,).")
    if not np.issubdtype(features.dtype, np.number) or not np.isfinite(features).all():
        raise ValueError(f"{name} features must contain finite numbers.")
    if not np.issubdtype(targets.dtype, np.integer):
        raise ValueError(f"{name} targets must be integer city indices.")
    if np.any((targets < 0) | (targets >= 100)):
        raise ValueError(f"{name} targets must be between 0 and 99.")

    visited = features[:, 100:200]
    if not np.isin(visited, (0, 1)).all():
        raise ValueError(f"{name} visited-city features must be binary.")
    if np.any(visited[np.arange(len(targets)), targets.astype(int)] != 0):
        raise ValueError(f"{name} targets must be unvisited cities.")

    return features.astype(np.float32, copy=False), targets.astype(np.int64, copy=False)


def create_data_loaders(
    datasets: dict,
    batch_size: int = 32,
    seed: int = 42,
    num_workers: int = 0,
    shuffle_train: bool = True,
    drop_last: bool = False,
) -> dict[str, DataLoader]:
    """Convert the shared NumPy split dictionary to deterministic loaders."""

    if not isinstance(datasets, dict):
        raise ValueError("datasets must be a dictionary.")
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer.")
    if (
        isinstance(num_workers, bool)
        or not isinstance(num_workers, int)
        or num_workers < 0
    ):
        raise ValueError("num_workers must be a non-negative integer.")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer.")
    if not isinstance(shuffle_train, bool) or not isinstance(drop_last, bool):
        raise ValueError("shuffle_train and drop_last must be booleans.")

    loaders = {}
    for split_name in ("train", "val", "test"):
        if split_name not in datasets:
            raise ValueError(f"Missing dataset split: {split_name}.")
        features, targets = _validate_dataset(split_name, datasets[split_name])
        tensors = TensorDataset(
            torch.from_numpy(np.ascontiguousarray(features)),
            torch.from_numpy(np.ascontiguousarray(targets)),
        )
        generator = (
            torch.Generator().manual_seed(seed)
            if split_name == "train"
            else None
        )
        loaders[split_name] = DataLoader(
            tensors,
            batch_size=batch_size,
            shuffle=shuffle_train if split_name == "train" else False,
            drop_last=drop_last if split_name == "train" else False,
            num_workers=num_workers,
            generator=generator,
        )
    return loaders


def _validate_inputs(
    distance_matrix: np.ndarray,
    normalized_matrix: np.ndarray,
    datasets: dict,
    test_routes: list[list[int]],
    config: dict,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    validate_distance_matrix(distance_matrix)
    validate_distance_matrix(normalized_matrix)
    if distance_matrix.shape != (100, 100) or normalized_matrix.shape != (100, 100):
        raise ValueError("Distance matrices must both have shape (100, 100).")
    if distance_matrix.max() <= 0:
        raise ValueError("distance_matrix must contain a positive distance.")
    if normalized_matrix.dtype != np.float32:
        raise ValueError("normalized_matrix must have dtype np.float32.")
    if np.any(normalized_matrix < 0) or np.any(normalized_matrix > 1):
        raise ValueError("normalized_matrix values must be between 0 and 1.")
    expected = distance_matrix / float(distance_matrix.max())
    if not np.allclose(normalized_matrix, expected, rtol=1e-5, atol=1e-7):
        raise ValueError(
            "normalized_matrix must be max-normalized from distance_matrix."
        )

    if not isinstance(datasets, dict):
        raise ValueError("datasets must be a dictionary.")
    validated = {
        name: _validate_dataset(name, datasets[name])
        for name in ("train", "val", "test")
        if name in datasets
    }
    if len(validated) != 3:
        missing = sorted({"train", "val", "test"} - set(validated))
        raise ValueError(f"Missing dataset splits: {', '.join(missing)}.")

    # Each state must encode exactly one current city and one start city.
    for split_name, (features, _) in validated.items():
        current = features[:, :100]
        start = features[:, 300:400]
        if not np.isin(current, (0, 1)).all() or not np.allclose(
            current.sum(axis=1), 1
        ):
            raise ValueError(f"{split_name} states need one current city.")
        if not np.isin(start, (0, 1)).all() or not np.allclose(start.sum(axis=1), 1):
            raise ValueError(f"{split_name} states need one starting city.")
        current_city = current.argmax(axis=1)
        start_city = start.argmax(axis=1)
        if np.any(features[np.arange(len(features)), 100 + current_city] != 1):
            raise ValueError(f"{split_name} current cities must be marked visited.")
        if np.any(features[np.arange(len(features)), 100 + start_city] != 1):
            raise ValueError(f"{split_name} starting cities must be marked visited.")
        if not np.allclose(features[:, 200:300], normalized_matrix[current_city]):
            raise ValueError(
                f"{split_name} distance features do not match current cities."
            )

    if not isinstance(test_routes, list) or not test_routes:
        raise ValueError("test_routes must be a non-empty list.")
    for route in test_routes:
        if (
            not isinstance(route, list)
            or len(route) != 101
            or any(
                isinstance(city, bool)
                or not isinstance(city, (int, np.integer))
                for city in route
            )
            or route[0] != route[-1]
            or set(route[:-1]) != set(range(100))
        ):
            raise ValueError("Each test route must be a valid 100-city tour.")

    if not isinstance(config, dict):
        raise ValueError("config must be a dictionary.")
    required = ("optimizers", "optimizer_params", "epochs", "batch_size", "random_seed")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing configuration values: {', '.join(missing)}.")
    if not isinstance(config["optimizers"], (tuple, list)):
        raise ValueError("optimizers must be a sequence of optimizer names.")
    if tuple(config["optimizers"]) != OPTIMIZERS:
        raise ValueError(
            f"optimizers must contain the required sequence: {OPTIMIZERS}."
        )
    if (
        isinstance(config["epochs"], bool)
        or not isinstance(config["epochs"], int)
        or config["epochs"] <= 0
    ):
        raise ValueError("epochs must be a positive integer.")
    if isinstance(config["random_seed"], bool) or not isinstance(
        config["random_seed"], int
    ):
        raise ValueError("random_seed must be an integer.")
    if not isinstance(config["optimizer_params"], dict):
        raise ValueError("optimizer_params must be a dictionary.")
    if (
        isinstance(config["batch_size"], bool)
        or not isinstance(config["batch_size"], int)
        or config["batch_size"] <= 0
    ):
        raise ValueError("batch_size must be a positive integer.")
    workers = config.get("num_workers", 0)
    if (
        isinstance(workers, bool)
        or not isinstance(workers, int)
        or workers < 0
    ):
        raise ValueError("num_workers must be a non-negative integer.")
    if not isinstance(config.get("shuffle_train", True), bool) or not isinstance(
        config.get("drop_last", False), bool
    ):
        raise ValueError("shuffle_train and drop_last must be booleans.")
    for optimizer_name in OPTIMIZERS:
        params = config["optimizer_params"].get(optimizer_name)
        if not isinstance(params, dict) or "lr" not in params:
            raise ValueError(f"optimizer_params.{optimizer_name} must define lr.")
    device = torch.device(config.get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("device must select CPU or CUDA.")
    if device.type == "cuda":
        raise ValueError("CUDA timing requires synchronization support in trainer.py.")
    return validated


def _serializable_config(config: dict) -> dict:
    def convert(value):
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        if isinstance(value, torch.device):
            return str(value)
        return value

    snapshot = convert(config)
    snapshot["learning_rate_scheduling"] = {"enabled": False}
    return snapshot


def _git_provenance() -> dict[str, object]:
    """Return the source revision and whether its checkout has local edits."""

    repository_root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"git_commit_id": None, "git_worktree_dirty": None}

    return {
        "git_commit_id": commit or None,
        "git_worktree_dirty": bool(status.strip()),
    }


def _fresh_loaders(validated: dict, config: dict) -> dict[str, DataLoader]:
    splits = {name: validated[name] for name in ("train", "val", "test")}
    return create_data_loaders(
        splits,
        batch_size=config["batch_size"],
        seed=config["random_seed"],
        num_workers=config.get("num_workers", 0),
        shuffle_train=config.get("shuffle_train", True),
        drop_last=config.get("drop_last", False),
    )


def run_benchmark(
    distance_matrix: np.ndarray,
    normalized_matrix: np.ndarray,
    datasets: dict,
    test_routes: list[list[int]],
    config: dict,
) -> dict:
    """Train and compare all configured optimizers under matched conditions."""

    validated = _validate_inputs(
        distance_matrix, normalized_matrix, datasets, test_routes, config
    )
    settings = copy.deepcopy(config)
    seed = settings["random_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model_settings = {
        key: settings.get(key, default)
        for key, default in (
            ("input_size", 400),
            ("hidden_sizes", (128, 64)),
            ("output_size", 100),
        )
    }
    expected_model = {
        "input_size": 400,
        "hidden_sizes": (128, 64),
        "output_size": 100,
    }
    if model_settings != expected_model:
        raise ValueError("Model architecture must match the shared interface.")
    device = torch.device(settings.get("device", "cpu"))
    initial_model = MLPModel(**model_settings)
    for optimizer_name in OPTIMIZERS:
        optimizer_params = copy.deepcopy(settings["optimizer_params"][optimizer_name])
        learning_rate = optimizer_params.pop("lr")
        create_optimizer(optimizer_name, initial_model, learning_rate, optimizer_params)
    _fresh_loaders(validated, settings)
    initial_state = {
        key: value.detach().clone() for key, value in initial_model.state_dict().items()
    }

    results = {
        "training_history": [],
        "benchmark_summary": [],
        "route_evaluation": [],
        "experiment_config": {},
    }
    hardware = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "python_version": platform.python_version(),
    }
    results["experiment_config"] = {
        **_serializable_config(settings),
        **_git_provenance(),
        "model_architecture": model_settings,
        "dataset_split_sizes": {
            name: {"samples": int(len(values[0]))} for name, values in validated.items()
        },
        "resolved_device": str(device),
        "hardware": hardware,
        "timing_method": "time.perf_counter; training only; CPU",
        "training_batch_order": "same seeded DataLoader generator for each optimizer",
        "initial_weights": "same cloned MLP state for each optimizer",
        "learning_rate_selection_protocol": settings.get(
            "learning_rate_selection_protocol", "configured optimizer-specific baseline"
        ),
        "failures": [],
        "route_failures": [],
    }

    for optimizer_name in OPTIMIZERS:
        summary = {
            "optimizer": optimizer_name,
            "status": "failed",
            "error_message": None,
            "test_accuracy": np.nan,
            "test_loss": np.nan,
            "final_train_loss": np.nan,
            "mean_epoch_time": np.nan,
            "total_training_time": np.nan,
            "route_validity_rate": np.nan,
            "mean_route_distance": np.nan,
            "mean_relative_gap": np.nan,
            "total_routes": len(test_routes),
            "valid_routes": 0,
            "relative_gap_count": 0,
        }
        try:
            torch.manual_seed(seed)
            model = MLPModel(**model_settings).to(device)
            model.load_state_dict(initial_state)
            loaders = _fresh_loaders(validated, settings)

            optimizer_params = copy.deepcopy(
                settings["optimizer_params"][optimizer_name]
            )
            learning_rate = optimizer_params.pop("lr")
            optimizer = create_optimizer(
                optimizer_name, model, learning_rate, optimizer_params
            )
            history = train_model(
                model,
                optimizer,
                loaders["train"],
                loaders["val"],
                settings["epochs"],
            )
            for epoch_index, values in enumerate(zip(*(history[key] for key in (
                "train_loss", "train_accuracy", "val_loss", "val_accuracy", "epoch_time"
            ))), start=1):
                results["training_history"].append(
                    dict(zip(TRAINING_COLUMNS, (optimizer_name, epoch_index, *values)))
                )

            test_metrics = evaluate_model(model, loaders["test"])
            route_rows = []
            for route_id, reference_route in enumerate(test_routes, start=1):
                record = {
                    "optimizer": optimizer_name,
                    "route_id": route_id,
                    "start_city": int(reference_route[0]),
                    "is_valid": False,
                    "predicted_distance": np.nan,
                    "reference_distance": calculate_route_distance(
                        distance_matrix, reference_route
                    ),
                    "distance_gap": np.nan,
                    "relative_gap_percent": np.nan,
                }
                try:
                    predicted_route = predict_route(
                        lambda features: predict_scores(model, features),
                        normalized_matrix,
                        int(reference_route[0]),
                    )
                    metrics = evaluate_route(
                        distance_matrix, predicted_route, reference_route
                    )
                    record.update(metrics)
                except (ValueError, FloatingPointError) as exc:
                    results["experiment_config"]["route_failures"].append(
                        {
                            "optimizer": optimizer_name,
                            "route_id": route_id,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                results["route_evaluation"].append(record)
                route_rows.append(record)

            valid_rows = [row for row in route_rows if row["is_valid"]]
            distances = [row["predicted_distance"] for row in valid_rows]
            gaps = [
                row["relative_gap_percent"]
                for row in valid_rows
                if row["relative_gap_percent"] is not None
                and np.isfinite(row["relative_gap_percent"])
            ]
            epoch_times = history["epoch_time"]
            summary.update(
                {
                    "status": "success",
                    "test_accuracy": test_metrics["accuracy"],
                    "test_loss": test_metrics["loss"],
                    "final_train_loss": history["train_loss"][-1],
                    "mean_epoch_time": float(np.mean(epoch_times)),
                    "total_training_time": float(np.sum(epoch_times)),
                    "route_validity_rate": len(valid_rows) / len(test_routes),
                    "mean_route_distance": (
                        float(np.mean(distances)) if distances else np.nan
                    ),
                    "mean_relative_gap": float(np.mean(gaps)) if gaps else np.nan,
                    "valid_routes": len(valid_rows),
                    "relative_gap_count": len(gaps),
                }
            )
        except Exception as exc:  # Preserve an explicit record for a failed run.
            summary["error_message"] = f"{type(exc).__name__}: {exc}"
            results["experiment_config"]["failures"].append(
                {"optimizer": optimizer_name, "error": summary["error_message"]}
            )

        results["benchmark_summary"].append(summary)

    return results


def save_benchmark_results(results: dict, output_dir: str = "results") -> None:
    """Write benchmark tables and the exact experiment configuration."""

    required = {
        "training_history",
        "benchmark_summary",
        "route_evaluation",
        "experiment_config",
    }
    if not isinstance(results, dict) or not required.issubset(results):
        raise ValueError("results is missing one or more required result sections.")
    output_path = Path(output_dir)
    try:
        output_path.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(results["training_history"], columns=TRAINING_COLUMNS).to_csv(
            output_path / "training_history.csv", index=False
        )
        pd.DataFrame(results["benchmark_summary"], columns=SUMMARY_COLUMNS).to_csv(
            output_path / "benchmark_summary.csv", index=False
        )
        pd.DataFrame(results["route_evaluation"], columns=ROUTE_COLUMNS).to_csv(
            output_path / "route_evaluation.csv", index=False
        )
        config_path = output_path / "experiment_config.json"
        with config_path.open("w", encoding="utf-8") as file:
            json.dump(
                _serializable_config(results["experiment_config"]),
                file,
                indent=2,
            )
    except OSError:
        raise
