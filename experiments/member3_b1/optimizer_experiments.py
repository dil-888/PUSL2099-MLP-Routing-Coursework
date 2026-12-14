
"""Controlled mock experiments for Member 3 - Category B1."""

import copy
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.mlp_model import MLPModel
from src.optimizers import create_optimizer
from src.trainer import train_model


SEED = 42
EPOCHS = 5
BATCH_SIZE = 32
SAMPLES = 320

CONFIGS = {
    "sgd": {"lr": 0.01},
    "sgd_momentum": {"lr": 0.01},
    "adam": {"lr": 0.001},
    "rmsprop": {"lr": 0.001},
    "adagrad": {"lr": 0.01},
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_mock_dataset():
    """Create valid 400-feature routing samples."""

    generator = torch.Generator().manual_seed(SEED)

    # Create a symmetric normalized mock distance matrix.
    distances = torch.rand(100, 100, generator=generator)
    distances = (distances + distances.T) / 2
    distances.fill_diagonal_(0.0)

    features = torch.zeros(SAMPLES, 400, dtype=torch.float32)
    targets = torch.empty(SAMPLES, dtype=torch.long)

    for i in range(SAMPLES):
        current_city = torch.randint(
            0, 100, (1,), generator=generator
        ).item()

        start_city = torch.randint(
            0, 100, (1,), generator=generator
        ).item()

        if start_city == current_city:
            start_city = (current_city + 1) % 100

        visited_mask = (
            torch.rand(100, generator=generator) < 0.5
        )

        # Current and starting cities must be visited.
        visited_mask[current_city] = True
        visited_mask[start_city] = True

        # Select the target from unvisited cities only.
        available_cities = torch.where(~visited_mask)[0]

        target_index = torch.randint(
            0, len(available_cities), (1,), generator=generator
        ).item()

        target_city = available_cities[target_index]
        targets[i] = target_city

        # Feature layout:
        # 0-99: current city one-hot
        # 100-199: visited-city mask
        # 200-299: normalized distances from current city
        # 300-399: starting city one-hot
        features[i, current_city] = 1.0
        features[i, 100:200] = visited_mask.float()
        features[i, 200:300] = distances[current_city]
        features[i, 300 + start_city] = 1.0

    return features, targets

def main():
    set_seed(SEED)

    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    features, targets = create_mock_dataset()

    dataset = TensorDataset(features, targets)

    # Create identical batch order for every optimizer.
    loader_generator = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
    )

    val_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    base_model = MLPModel()
    initial_state = copy.deepcopy(base_model.state_dict())

    results = []

    for name, config in CONFIGS.items():
        print(f"\nRunning experiment: {name}")

        set_seed(SEED)

        model = MLPModel()
        model.load_state_dict(initial_state)

        optimizer = create_optimizer(
            name=name,
            model=model,
            learning_rate=config["lr"],
        )

        # Recreate the same shuffled batch order.
        loader_generator = torch.Generator().manual_seed(SEED)

        train_loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=loader_generator,
        )

        history = train_model(
            model=model,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=EPOCHS,
        )

        results.append({
            "optimizer": name,
            "learning_rate": config["lr"],
            "epochs": EPOCHS,
            "final_train_loss": history["train_loss"][-1],
            "final_train_accuracy": history["train_accuracy"][-1],
            "final_val_loss": history["val_loss"][-1],
            "final_val_accuracy": history["val_accuracy"][-1],
            "total_epoch_time": sum(history["epoch_time"]),
        })

        with open(
            output_dir / f"{name}_history.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(history, file, indent=4)

    csv_path = output_dir / "optimizer_comparison.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nEXPERIMENT SUMMARY")

    for result in results:
        print(
            f"{result['optimizer']:15} "
            f"Val Loss: {result['final_val_loss']:.4f} "
            f"Val Accuracy: {result['final_val_accuracy']:.4f}"
        )

    print(f"\nResults saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
