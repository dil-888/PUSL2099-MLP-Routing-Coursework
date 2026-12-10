
"""Optimizer factory for the routing MLP."""

import math

import torch
from torch import nn


DEFAULT_OPTIMIZER_PARAMS = {
    "sgd": {
        "momentum": 0.0,
        "dampening": 0.0,
        "nesterov": False,
        "weight_decay": 0.0,
    },
    "sgd_momentum": {
        "momentum": 0.9,
        "dampening": 0.0,
        "nesterov": False,
        "weight_decay": 0.0,
    },
    "adam": {
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0.0,
    },
    "rmsprop": {
        "alpha": 0.99,
        "eps": 1e-8,
        "momentum": 0.0,
        "centered": False,
        "weight_decay": 0.0,
    },
    "adagrad": {
        "eps": 1e-10,
        "lr_decay": 0.0,
        "initial_accumulator_value": 0.0,
        "weight_decay": 0.0,
    },
}


def create_optimizer(
    name: str,
    model: nn.Module,
    learning_rate: float,
    optimizer_params: dict | None = None,
) -> torch.optim.Optimizer:
    """Create a fresh PyTorch optimizer for the supplied model."""

    if not isinstance(name, str):
        raise ValueError("Optimizer name must be a string.")

    name = name.strip().lower()

    optimizer_classes = {
        "sgd": torch.optim.SGD,
        "sgd_momentum": torch.optim.SGD,
        "adam": torch.optim.Adam,
        "rmsprop": torch.optim.RMSprop,
        "adagrad": torch.optim.Adagrad,
    }

    if name not in optimizer_classes:
        raise ValueError(f"Unsupported optimizer: {name}")

    if isinstance(learning_rate, bool):
        raise ValueError("Learning rate must be a positive finite number.")

    try:
        valid_lr = math.isfinite(learning_rate) and learning_rate > 0
    except (TypeError, ValueError):
        valid_lr = False

    if not valid_lr:
        raise ValueError("Learning rate must be a positive finite number.")

    if not isinstance(model, nn.Module):
        raise ValueError("model must be a PyTorch nn.Module.")

    if optimizer_params is None:
        params = {}
    elif isinstance(optimizer_params, dict):
        params = optimizer_params.copy()
    else:
        raise ValueError("optimizer_params must be a dictionary or None.")

    if "lr" in params:
        raise ValueError(
            "Do not include 'lr' in optimizer_params; "
            "pass it through learning_rate instead."
        )

    settings = DEFAULT_OPTIMIZER_PARAMS[name].copy()
    settings.update(params)

    try:
        return optimizer_classes[name](
            model.parameters(),
            lr=float(learning_rate),
            **settings,
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(
            f"Invalid parameters for optimizer '{name}': {exc}"
        ) from exc