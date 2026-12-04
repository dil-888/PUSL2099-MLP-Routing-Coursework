import numpy as np
import torch
from torch import nn


class MLPModel(nn.Module):
    def __init__(
        self,
        input_size: int = 400,
        hidden_sizes: tuple[int, ...] = (128, 64),
        output_size: int = 100,
    ) -> None:
        super().__init__()
        self.input_size = input_size

        layers: list[nn.Module] = []
        previous_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(previous_size, hidden_size))
            layers.append(nn.ReLU())
            previous_size = hidden_size

        layers.append(nn.Linear(previous_size, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.input_size:
            raise ValueError(
                f"Expected input shape (B, {self.input_size}), got {tuple(x.shape)}."
            )

        return self.network(x)


def predict_scores(model: nn.Module, features: np.ndarray) -> np.ndarray:
    if features.shape != (400,):
        raise ValueError(f"Expected feature shape (400,), got {features.shape}.")

    device = next(model.parameters()).device
    inputs = torch.as_tensor(
        features, dtype=torch.float32, device=device
    ).unsqueeze(0)

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            scores = model(inputs)

        if scores.shape != (1, 100):
            raise ValueError(
                f"Expected output shape (1, 100), got {tuple(scores.shape)}."
            )

        if not torch.isfinite(scores).all():
            raise FloatingPointError("Model returned non-finite scores.")

        return scores.squeeze(0).to(device="cpu", dtype=torch.float32).numpy()
    finally:
        model.train(was_training)