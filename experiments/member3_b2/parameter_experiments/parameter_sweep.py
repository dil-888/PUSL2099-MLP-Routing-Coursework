
"""B2 optimizer-specific parameter experiments using real routing data.

Uses training and validation splits only.
The test split is reserved for final evaluation.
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
from src.optimizers import DEFAULT_OPTIMIZER_PARAMS, create_optimizer
from src.trainer import train_model
from experiments.member3_b2.selection_policy import (
    SELECTION_POLICY,
    select_best_configuration,
    select_best_epoch,
)


OUTPUT_DIR = Path(__file__).resolve().parent / "results"
LOG_DIR = Path(__file__).resolve().parent / "logs"

# Learning rates selected by the B2 real-data learning-rate experiment.
SELECTED_LEARNING_RATES = {
    "sgd": 0.01,
    "sgd_momentum": 0.01,
    "adam": 0.0001,
    "rmsprop": 0.0001,
    "adagrad": 0.01,
}

# Each group changes one optimizer-specific parameter at a time.
EXPERIMENTS = {
    "sgd": [
        {"weight_decay": 0.0},
        {"weight_decay": 0.0001},
        {"weight_decay": 0.001},
    ],
    "sgd_momentum": [
        {"momentum": 0.0},
        {"momentum": 0.5},
        {"momentum": 0.9},
    ],
    "adam": [
        {"betas": (0.8, 0.999)},
        {"betas": (0.9, 0.999)},
        {"betas": (0.95, 0.999)},
    ],
    "rmsprop": [
        {"alpha": 0.9},
        {"alpha": 0.99},
        {"alpha": 0.999},
    ],
    "adagrad": [
        {"initial_accumulator_value": 0.0},
        {"initial_accumulator_value": 0.1},
        {"initial_accumulator_value": 0.5},
    ],
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loaders(train_data, val_data, batch_size, seed):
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


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    settings = copy.deepcopy(CONFIG)
    seed = settings["random_seed"]

    print("Loading actual routing dataset...")
    distance_matrix = load_distance_matrix(
        str(PROJECT_ROOT / settings["data_path"])
    )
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
    print("Test data will remain unused.")

    # Create one shared initial model state for all 15 configurations.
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

    summary_rows = []
    total_runs = sum(len(items) for items in EXPERIMENTS.values())
    run_number = 0

    log_path = LOG_DIR / "parameter_sweep.log"

    with log_path.open("w", encoding="utf-8") as log_file:
        with redirect_stdout(log_file):

            for optimizer_name, parameter_candidates in EXPERIMENTS.items():

                for candidate_index, changed_params in enumerate(
                    parameter_candidates, start=1
                ):
                    run_number += 1
                    run_id = f"{optimizer_name}_parameter_{candidate_index}"

                    print(
                        f"\nRun {run_number}/{total_runs}: "
                        f"{optimizer_name}, parameters={changed_params}"
                    )

                    try:
                        set_seed(seed)

                        model = MLPModel(
                            input_size=settings["input_size"],
                            hidden_sizes=tuple(settings["hidden_sizes"]),
                            output_size=settings["output_size"],
                        )
                        model.load_state_dict(initial_state)

                        optimizer_params = copy.deepcopy(
                            DEFAULT_OPTIMIZER_PARAMS[optimizer_name]
                        )
                        optimizer_params.update(changed_params)

                        optimizer = create_optimizer(
                            optimizer_name,
                            model,
                            SELECTED_LEARNING_RATES[optimizer_name],
                            optimizer_params,
                        )

                        train_loader, val_loader = make_loaders(
                            train_data,
                            val_data,
                            settings["batch_size"],
                            seed,
                        )

                        history = train_model(
                            model,
                            optimizer,
                            train_loader,
                            val_loader,
                            settings["epochs"],
                        )

                        best_metrics = select_best_epoch(history)

                        history_record = {
                            "optimizer": optimizer_name,
                            "learning_rate": SELECTED_LEARNING_RATES[
                                optimizer_name
                            ],
                            "changed_parameters": json_safe(changed_params),
                            "effective_optimizer_parameters": json_safe(
                                optimizer_params
                            ),
                            **best_metrics,
                            **history,
                        }

                        with (
                            OUTPUT_DIR / f"{run_id}_history.json"
                        ).open("w", encoding="utf-8") as history_file:
                            json.dump(history_record, history_file, indent=2)

                        summary_rows.append({
                            "optimizer": optimizer_name,
                            "learning_rate": SELECTED_LEARNING_RATES[
                                optimizer_name
                            ],
                            "changed_parameters": json.dumps(
                                json_safe(changed_params)
                            ),
                            "status": "success",
                            **best_metrics,
                            "final_train_loss": float(
                                history["train_loss"][-1]
                            ),
                            "final_validation_loss": float(
                                history["val_loss"][-1]
                            ),
                            "final_validation_accuracy": float(
                                history["val_accuracy"][-1]
                            ),
                            "error_message": "",
                        })

                        print(
                            "Completed: validation accuracy="
                            f"{best_metrics['best_validation_accuracy']:.6f}"
                        )

                    except Exception as error:
                        message = f"{type(error).__name__}: {error}"
                        print(f"FAILED: {message}")

                        summary_rows.append({
                            "optimizer": optimizer_name,
                            "learning_rate": SELECTED_LEARNING_RATES[
                                optimizer_name
                            ],
                            "changed_parameters": json.dumps(
                                json_safe(changed_params)
                            ),
                            "status": "failed",
                            "best_validation_epoch": None,
                            "best_validation_loss": None,
                            "best_validation_accuracy": None,
                            "final_train_loss": None,
                            "final_validation_loss": None,
                            "final_validation_accuracy": None,
                            "error_message": message,
                        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        OUTPUT_DIR / "parameter_comparison.csv",
        index=False,
    )

    successful = summary[summary["status"] == "success"].copy()

    if not successful.empty:
        best_rows = [
            select_best_configuration(group.to_dict("records"))
            for _, group in successful.groupby("optimizer")
        ]
        best_per_optimizer = pd.DataFrame(best_rows)

        best_per_optimizer.to_csv(
            OUTPUT_DIR / "best_parameters.csv",
            index=False,
        )

    experiment_config = {
        "experiment": "B2 optimizer-specific parameter comparison",
        "dataset": settings["data_path"],
        "random_seed": seed,
        "epochs": settings["epochs"],
        "batch_size": settings["batch_size"],
        "training_samples": int(len(train_data[1])),
        "validation_samples": int(len(val_data[1])),
        "test_data_used": False,
        "selection_metric": SELECTION_POLICY,
        "learning_rates": SELECTED_LEARNING_RATES,
        "parameter_candidates": json_safe(EXPERIMENTS),
        "initial_weights": "Identical cloned model state for all configurations",
        "optimizer_state": "Fresh optimizer for every configuration",
        "training_order": "Same seeded DataLoader generator for every run",
        "successful_runs": int((summary["status"] == "success").sum()),
        "failed_runs": int((summary["status"] == "failed").sum()),
    }

    with (
        OUTPUT_DIR / "experiment_config.json"
    ).open("w", encoding="utf-8") as config_file:
        json.dump(experiment_config, config_file, indent=2)

    print("\nParameter experiment finished.")
    print(f"Successful runs: {experiment_config['successful_runs']}")
    print(f"Failed runs: {experiment_config['failed_runs']}")
    print(f"Results directory: {OUTPUT_DIR}")
    print(f"Training log: {log_path}")

    if not successful.empty:
        print("\nBest parameter configuration per optimizer:")
        print(
            best_per_optimizer[
                ["optimizer", "best_validation_accuracy",
                 "best_validation_loss"]
            ]
            .to_string()
        )


if __name__ == "__main__":
    main()
