import copy
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimizers import DEFAULT_OPTIMIZER_PARAMS, create_optimizer
from src.mlp_model import MLPModel
from src.trainer import train_model
from experiments.member3_b2.selection_policy import (
    select_best_configuration,
    select_best_epoch,
)


SEED = 42
SAMPLES = 320
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATES = [0.0001, 0.001, 0.01]

OPTIMIZERS = ["sgd", "sgd_momentum", "adam", "rmsprop", "adagrad"]

RESULTS_DIR = Path(__file__).parent / "results"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_mock_dataset():
    generator = torch.Generator().manual_seed(SEED)

    features = torch.randn(SAMPLES, 400, generator=generator)
    targets = torch.randint(0, 100, (SAMPLES,), generator=generator)

    visited_mask = (
        torch.rand(SAMPLES, 100, generator=generator) < 0.5
    )

    rows = torch.arange(SAMPLES)
    visited_mask[rows, targets] = False

    features[:, 100:200] = visited_mask.float()

    dataset = TensorDataset(features, targets)

    train_size = 256
    val_size = SAMPLES - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    return train_dataset, val_dataset


def main():
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_dataset, val_dataset = create_mock_dataset()

    base_model = MLPModel()
    initial_weights = copy.deepcopy(base_model.state_dict())

    results = []

    for optimizer_name in OPTIMIZERS:
        for learning_rate in LEARNING_RATES:
            print(
                f"\nRunning {optimizer_name} "
                f"with learning rate {learning_rate}"
            )

            set_seed(SEED)

            model = MLPModel()
            model.load_state_dict(initial_weights)

            optimizer_params = copy.deepcopy(
                DEFAULT_OPTIMIZER_PARAMS[optimizer_name]
            )

            optimizer = create_optimizer(
                optimizer_name,
                model,
                learning_rate,
                optimizer_params
            )

            train_loader = DataLoader(
                train_dataset,
                batch_size=BATCH_SIZE,
                shuffle=True,
                generator=torch.Generator().manual_seed(SEED)
            )

            val_loader = DataLoader(
                val_dataset,
                batch_size=BATCH_SIZE,
                shuffle=False
            )

            start_time = time.perf_counter()

            history = train_model(
                model,
                optimizer,
                train_loader,
                val_loader,
                epochs=EPOCHS
            )

            elapsed = time.perf_counter() - start_time

            result = {
                "optimizer": optimizer_name,
                "learning_rate": learning_rate,
                "epochs": EPOCHS,
                **select_best_epoch(history),
                "final_train_loss": history["train_loss"][-1],
                "final_train_accuracy": history["train_accuracy"][-1],
                "final_val_loss": history["val_loss"][-1],
                "final_val_accuracy": history["val_accuracy"][-1],
                "total_time_seconds": elapsed,
            }

            results.append(result)

            filename = (
                f"{optimizer_name}_lr_{learning_rate}_history.json"
            )

            with open(RESULTS_DIR / filename, "w") as file:
                json.dump(history, file, indent=4)

            print(
                f"Validation loss: {result['final_val_loss']:.4f} | "
                f"Validation accuracy: "
                f"{result['final_val_accuracy']:.4f}"
            )

    csv_path = RESULTS_DIR / "learning_rate_comparison.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    best_per_optimizer = [
        select_best_configuration(
            [row for row in results if row["optimizer"] == optimizer_name]
        )
        for optimizer_name in OPTIMIZERS
    ]
    best_path = RESULTS_DIR / "best_learning_rates.csv"
    with best_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=best_per_optimizer[0].keys())
        writer.writeheader()
        writer.writerows(best_per_optimizer)

    print("\nLEARNING RATE EXPERIMENT SUMMARY")

    for result in results:
        print(
            f"{result['optimizer']:12} "
            f"LR={result['learning_rate']:<8} "
            f"Val Loss={result['final_val_loss']:.4f} "
            f"Val Accuracy={result['final_val_accuracy']:.4f}"
        )

    best = select_best_configuration(
        results,
        accuracy_key="best_validation_accuracy",
        loss_key="best_validation_loss",
    )

    print("\nBest configuration in this synthetic experiment:")
    print(best)
    print(f"Best learning rates by optimizer: {best_path}")


if __name__ == "__main__":
    main()
