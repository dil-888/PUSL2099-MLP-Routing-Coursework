
"""Real-data learning-rate sweep for Member 3.

Uses training and validation data only. The test split is not evaluated
or used for learning-rate selection.
"""

from __future__ import annotations

import copy
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CONFIG
from src.data_loader import load_distance_matrix
from src.preprocessing import normalize_distance_matrix, validate_distance_matrix
from src.routing import (
    generate_reference_routes,
    generate_training_data,
    split_routes,
)
from src.mlp_model import MLPModel
from src.optimizers import create_optimizer
from src.trainer import train_model
from experiments.member3_b2.selection_policy import (
    SELECTION_POLICY,
    select_best_configuration,
    select_best_epoch,
)


OUTPUT_DIR = Path(__file__).resolve().parent / "results"
LOG_DIR = Path(__file__).resolve().parent / "logs"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loaders(
    train_data: tuple[np.ndarray, np.ndarray],
    val_data: tuple[np.ndarray, np.ndarray],
    batch_size: int,
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    train_features, train_targets = train_data
    val_features, val_targets = val_data

    train_dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(train_features)),
        torch.from_numpy(np.ascontiguousarray(train_targets)),
    )
    val_dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(val_features)),
        torch.from_numpy(np.ascontiguousarray(val_targets)),
    )

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        drop_last=False,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    return train_loader, val_loader


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    settings = copy.deepcopy(CONFIG)
    seed = settings["random_seed"]

    print("Loading the real routing dataset...")
    matrix_path = PROJECT_ROOT / settings["data_path"]
    distance_matrix = load_distance_matrix(str(matrix_path))
    validate_distance_matrix(distance_matrix)

    normalized_matrix = normalize_distance_matrix(distance_matrix)

    print("Generating reference routes and data splits...")
    routes = generate_reference_routes(distance_matrix)

    train_routes, val_routes, _test_routes = split_routes(
        routes,
        train_ratio=settings["train_ratio"],
        val_ratio=settings["val_ratio"],
        seed=seed,
    )

    train_data = generate_training_data(train_routes, normalized_matrix)
    val_data = generate_training_data(val_routes, normalized_matrix)

    print(f"Training samples: {len(train_data[1])}")
    print(f"Validation samples: {len(val_data[1])}")
    print("Test data will not be used in this experiment.")

    # Create one common initial model state for all configurations.
    set_seed(seed)
    initial_model = MLPModel(
        input_size=settings["input_size"],
        hidden_sizes=tuple(settings["hidden_sizes"]),
        output_size=settings["output_size"],
    )

    initial_state = {
        key: value.detach().clone()
        for key, value in initial_model.state_dict().items()
    }

    optimizers = settings["optimizers"]
    learning_rates = settings["learning_rate_candidates"]
    epochs = settings["epochs"]
    batch_size = settings["batch_size"]

    summary_rows = []
    experiment_histories = {}

    total_runs = len(optimizers) * len(learning_rates)
    run_number = 0

    log_path = LOG_DIR / "learning_rate_sweep.log"

    with log_path.open("w", encoding="utf-8") as log_file:
        with redirect_stdout(log_file):
            for optimizer_name in optimizers:
                for learning_rate in learning_rates:
                    run_number += 1
                    run_id = f"{optimizer_name}_lr_{learning_rate:g}"

                    print(
                        f"\nRun {run_number}/{total_runs}: "
                        f"{optimizer_name}, learning rate={learning_rate}"
                    )

                    try:
                        set_seed(seed)

                        model = MLPModel(
                            input_size=settings["input_size"],
                            hidden_sizes=tuple(settings["hidden_sizes"]),
                            output_size=settings["output_size"],
                        )
                        model.load_state_dict(initial_state)

                        params = copy.deepcopy(
                            settings["optimizer_params"][optimizer_name]
                        )
                        params.pop("lr", None)

                        optimizer = create_optimizer(
                            optimizer_name,
                            model,
                            learning_rate,
                            params,
                        )

                        train_loader, val_loader = make_loaders(
                            train_data,
                            val_data,
                            batch_size,
                            seed,
                        )

                        history = train_model(
                            model,
                            optimizer,
                            train_loader,
                            val_loader,
                            epochs,
                        )

                        best_metrics = select_best_epoch(history)

                        history_record = {
                            "optimizer": optimizer_name,
                            "learning_rate": learning_rate,
                            "epochs": epochs,
                            **history,
                            **best_metrics,
                        }

                        history_path = OUTPUT_DIR / f"{run_id}_history.json"
                        with history_path.open(
                            "w", encoding="utf-8"
                        ) as history_file:
                            json.dump(history_record, history_file, indent=2)

                        experiment_histories[run_id] = history_record

                        summary_rows.append({
                            "optimizer": optimizer_name,
                            "learning_rate": learning_rate,
                            "status": "success",
                            **best_metrics,
                            "final_train_loss": float(history["train_loss"][-1]),
                            "final_validation_loss": float(history["val_loss"][-1]),
                            "final_validation_accuracy": float(
                                history["val_accuracy"][-1]
                            ),
                            "mean_epoch_time": float(
                                np.mean(history["epoch_time"])
                            ),
                            "error_message": "",
                        })

                        print(
                            f"Completed: best validation accuracy="
                            f"{best_metrics['best_validation_accuracy']:.6f}"
                        )

                    except Exception as error:
                        message = f"{type(error).__name__}: {error}"
                        print(f"FAILED: {message}")

                        summary_rows.append({
                            "optimizer": optimizer_name,
                            "learning_rate": learning_rate,
                            "status": "failed",
                            "best_validation_epoch": None,
                            "best_validation_loss": None,
                            "best_validation_accuracy": None,
                            "final_train_loss": None,
                            "final_validation_loss": None,
                            "final_validation_accuracy": None,
                            "mean_epoch_time": None,
                            "error_message": message,
                        })

    summary = pd.DataFrame(summary_rows)
    summary_path = OUTPUT_DIR / "learning_rate_comparison.csv"
    summary.to_csv(summary_path, index=False)

    successful = summary[summary["status"] == "success"].copy()

    if not successful.empty:
        best_rows = [
            select_best_configuration(group.to_dict("records"))
            for _, group in successful.groupby("optimizer")
        ]
        best_per_optimizer = pd.DataFrame(best_rows)

        best_per_optimizer.to_csv(
            OUTPUT_DIR / "best_learning_rates.csv",
            index=False,
        )

    experiment_config = {
        "experiment": "Member 3 real-data learning-rate sweep",
        "dataset": settings["data_path"],
        "random_seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizers": list(optimizers),
        "learning_rate_candidates": list(learning_rates),
        "training_samples": int(len(train_data[1])),
        "validation_samples": int(len(val_data[1])),
        "model_architecture": {
            "input_size": settings["input_size"],
            "hidden_sizes": list(settings["hidden_sizes"]),
            "output_size": settings["output_size"],
        },
        "initial_weights": "Identical cloned model state for every run",
        "training_order": "Same seeded DataLoader generator for every run",
        "optimizer_state": "Fresh optimizer for every configuration",
        "selection_metric": SELECTION_POLICY,
        "test_data_used": False,
        "successful_runs": int(
            (summary["status"] == "success").sum()
        ),
        "failed_runs": int(
            (summary["status"] == "failed").sum()
        ),
    }

    with (OUTPUT_DIR / "experiment_config.json").open(
        "w", encoding="utf-8"
    ) as config_file:
        json.dump(experiment_config, config_file, indent=2)

    print("\nExperiment finished.")
    print(f"Successful runs: {experiment_config['successful_runs']}")
    print(f"Failed runs: {experiment_config['failed_runs']}")
    print(f"Comparison: {summary_path}")
    print(f"Training log: {log_path}")

    if not successful.empty:
        print("\nBest learning rate for each optimizer:")
        print(best_per_optimizer[
            ["optimizer", "learning_rate", "best_validation_accuracy",
             "best_validation_loss"]
        ].to_string(index=False))


if __name__ == "__main__":
    main()
