
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.mlp_model import MLPModel
from src.optimizers import create_optimizer
from src.trainer import evaluate_model, train_model


@pytest.fixture
def sample_data():
    torch.manual_seed(42)

    features = torch.randn(20, 400, dtype=torch.float32)

    # Make sure every sample has at least one unvisited city.
    features[:, 100:200] = 0

    targets = torch.randint(0, 100, (20,), dtype=torch.long)

    dataset = TensorDataset(features, targets)

    return DataLoader(dataset, batch_size=5)


@pytest.mark.parametrize(
    "name",
    ["sgd", "sgd_momentum", "adam", "rmsprop", "adagrad"],
)
def test_create_optimizer(name):
    model = MLPModel()
    optimizer = create_optimizer(name, model, 0.001)

    assert isinstance(optimizer, torch.optim.Optimizer)


def test_create_optimizer_rejects_invalid_name():
    model = MLPModel()

    with pytest.raises(ValueError):
        create_optimizer("invalid", model, 0.001)


def test_evaluate_model(sample_data):
    model = MLPModel()

    model.train()
    result = evaluate_model(model, sample_data)

    assert "loss" in result
    assert "accuracy" in result
    assert result["loss"] >= 0
    assert 0 <= result["accuracy"] <= 1

    # Evaluation must restore the previous training mode.
    assert model.training is True


def test_train_model(sample_data):
    model = MLPModel()
    optimizer = create_optimizer("adam", model, 0.001)

    history = train_model(
        model,
        optimizer,
        sample_data,
        sample_data,
        epochs=2,
    )

    expected_keys = {
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "epoch_time",
    }

    assert set(history.keys()) == expected_keys

    for values in history.values():
        assert len(values) == 2

    assert all(loss >= 0 for loss in history["train_loss"])
    assert all(loss >= 0 for loss in history["val_loss"])

    assert all(0 <= accuracy <= 1 for accuracy in history["train_accuracy"])
    assert all(0 <= accuracy <= 1 for accuracy in history["val_accuracy"])

    assert all(duration >= 0 for duration in history["epoch_time"])


def test_train_model_rejects_invalid_epochs(sample_data):
    model = MLPModel()
    optimizer = create_optimizer("adam", model, 0.001)

    with pytest.raises(ValueError):
        train_model(model, optimizer, sample_data, sample_data, epochs=0)
