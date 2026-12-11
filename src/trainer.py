"""Training and evaluation functions for the routing model."""

import time

import torch

from torch.utils.data import DataLoader

from src.loss import calculate_loss, mask_visited_logits

def evaluate_model(
    model: torch.nn.Module,
    data_loader: DataLoader,
) -> dict[str, float]:
    """Evaluate model loss and masked classification accuracy."""

    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    try:
        with torch.no_grad():
            for batch in data_loader:

                if not isinstance(batch, (tuple, list)) or len(batch) != 2:
                    raise ValueError(
                        "Each batch must contain exactly (features, targets)."
                    )

                features, targets = batch

                if not isinstance(features, torch.Tensor) or not isinstance(
                  targets, torch.Tensor
                ):
                  raise ValueError("Features and targets must be tensors.")

                if features.ndim != 2 or features.shape[1] != 400:
                    raise ValueError("Features must have shape (B, 400).")

                if targets.ndim != 1 or targets.shape[0] != features.shape[0]:
                    raise ValueError("Targets must have shape (B,).")

                if features.dtype != torch.float32:
                    raise ValueError("Features must have dtype torch.float32.")

                if targets.dtype != torch.long:
                    raise ValueError("Targets must have dtype torch.long.")

                parameter = next(model.parameters(), None)
                device = parameter.device if parameter is not None else torch.device("cpu")

                features = features.to(device)
                targets = targets.to(device)

                visited_mask = features[:, 100:200].bool()

                logits = model(features)

                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Model produced non-finite logits.")

                loss = calculate_loss(logits, targets, visited_mask)

                if not torch.isfinite(loss):
                    raise FloatingPointError("Loss is not finite.")

                masked_logits = mask_visited_logits(
                    logits, visited_mask
                )

                predictions = masked_logits.argmax(dim=1)

                batch_size = features.shape[0]

                total_loss += loss.item() * batch_size
                total_correct += (predictions == targets).sum().item()
                total_samples += batch_size

        if total_samples == 0:
            raise ValueError("DataLoader is empty.")

        return {
            "loss": total_loss / total_samples,
            "accuracy": total_correct / total_samples,
        }

    finally:
        model.train(was_training)

def train_model(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
) -> dict[str, list[float]]:
    """Train the model and evaluate it after each epoch."""

    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("epochs must be a positive integer.")

    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "epoch_time": [],
    }

    for epoch in range(epochs):
        model.train()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        start_time = time.perf_counter()

        for batch in train_loader:

            if not isinstance(batch, (tuple, list)) or len(batch) != 2:
                raise ValueError(
                    "Each batch must contain exactly (features, targets)."
                )

            features, targets = batch

            if not isinstance(features, torch.Tensor) or not isinstance(
                targets, torch.Tensor
            ):
                raise ValueError("Features and targets must be tensors.")

            if features.ndim != 2 or features.shape[1] != 400:
                raise ValueError("Features must have shape (B, 400).")

            if targets.ndim != 1 or targets.shape[0] != features.shape[0]:
                raise ValueError("Targets must have shape (B,).")

            if features.dtype != torch.float32:
                raise ValueError("Features must have dtype torch.float32.")

            if targets.dtype != torch.long:
                raise ValueError("Targets must have dtype torch.long.")

            features = features.to(device)
            targets = targets.to(device)

            visited_mask = features[:, 100:200].bool()

            optimizer.zero_grad()

            logits = model(features)

            if not torch.isfinite(logits).all():
                raise FloatingPointError("Model produced non-finite logits.")

            loss = calculate_loss(logits, targets, visited_mask)

            if not torch.isfinite(loss):
                raise FloatingPointError("Loss is not finite.")

            loss.backward()
            optimizer.step()

            masked_logits = mask_visited_logits(logits, visited_mask)
            predictions = masked_logits.argmax(dim=1)

            batch_size = features.shape[0]

            total_loss += loss.item() * batch_size
            total_correct += (predictions == targets).sum().item()
            total_samples += batch_size

        if total_samples == 0:
            raise ValueError("Training DataLoader is empty.")

        elapsed_time = time.perf_counter() - start_time

        train_loss = total_loss / total_samples
        train_accuracy = total_correct / total_samples

        validation = evaluate_model(model, val_loader)

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(validation["loss"])
        history["val_accuracy"].append(validation["accuracy"])
        history["epoch_time"].append(elapsed_time)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Val Loss: {validation['loss']:.4f} | "
            f"Val Accuracy: {validation['accuracy']:.4f} | "
            f"Time: {elapsed_time:.2f}s"
        )

    return history