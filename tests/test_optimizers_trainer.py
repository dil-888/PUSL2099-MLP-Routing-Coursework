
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

    assert all(
    torch.isfinite(torch.tensor(duration)).item() and duration >= 0
    for duration in history["epoch_time"]
)


def test_train_model_rejects_invalid_epochs(sample_data):
    model = MLPModel()
    optimizer = create_optimizer("adam", model, 0.001)

    with pytest.raises(ValueError):
        train_model(model, optimizer, sample_data, sample_data, epochs=0)


def test_train_model_with_mock_loss_dependencies(sample_data, monkeypatch):
    import src.trainer as trainer

    calls = {"loss": 0, "mask": 0}

    def mock_calculate_loss(logits, targets, visited_mask):
        calls["loss"] += 1
        return torch.nn.functional.cross_entropy(logits, targets)

    def mock_mask_visited_logits(logits, visited_mask):
        calls["mask"] += 1
        return logits

    monkeypatch.setattr(trainer, "calculate_loss", mock_calculate_loss)
    monkeypatch.setattr(trainer, "mask_visited_logits", mock_mask_visited_logits)

    model = MLPModel()
    optimizer = create_optimizer("adam", model, 0.001)

    history = trainer.train_model(
        model,
        optimizer,
        sample_data,
        sample_data,
        epochs=1,
    )

    assert len(history["train_loss"]) == 1
    assert len(history["val_loss"]) == 1
    assert calls["loss"] > 0
    assert calls["mask"] > 0


def test_train_model_rejects_non_finite_loss(sample_data, monkeypatch):
    import src.trainer as trainer

    def mock_non_finite_loss(logits, targets, visited_mask):
        return logits.sum() * float("nan")

    monkeypatch.setattr(trainer, "calculate_loss", mock_non_finite_loss)

    model = MLPModel()
    optimizer = create_optimizer("adam", model, 0.001)

    with pytest.raises(FloatingPointError, match="Loss is not finite"):
        trainer.train_model(
            model,
            optimizer,
            sample_data,
            sample_data,
            epochs=1,
        )


def test_train_model_rejects_invalid_feature_shape():
    features = torch.randn(4, 399, dtype=torch.float32)
    targets = torch.randint(0, 100, (4,), dtype=torch.long)
    loader = DataLoader(TensorDataset(features, targets), batch_size=2)

    model = MLPModel()
    optimizer = create_optimizer("adam", model, 0.001)

    with pytest.raises(ValueError, match="Features must have shape"):
        train_model(model, optimizer, loader, loader, epochs=1)


def test_train_model_rejects_invalid_target_shape():
    features = torch.randn(4, 400, dtype=torch.float32)
    targets = torch.randint(0, 100, (4, 1), dtype=torch.long)
    loader = DataLoader(TensorDataset(features, targets), batch_size=2)

    model = MLPModel()
    optimizer = create_optimizer("adam", model, 0.001)

    with pytest.raises(ValueError, match="Targets must have shape"):
        train_model(model, optimizer, loader, loader, epochs=1)


def test_train_model_rejects_invalid_feature_dtype():
    features = torch.randn(4, 400, dtype=torch.float64)
    targets = torch.randint(0, 100, (4,), dtype=torch.long)
    loader = DataLoader(TensorDataset(features, targets), batch_size=2)

    model = MLPModel()
    optimizer = create_optimizer("adam", model, 0.001)

    with pytest.raises(ValueError, match="Features must have dtype"):
        train_model(model, optimizer, loader, loader, epochs=1)


def test_train_model_rejects_invalid_target_dtype():
    features = torch.randn(4, 400, dtype=torch.float32)
    targets = torch.randint(0, 100, (4,), dtype=torch.int32)
    loader = DataLoader(TensorDataset(features, targets), batch_size=2)

    model = MLPModel()
    optimizer = create_optimizer("adam", model, 0.001)

    with pytest.raises(ValueError, match="Targets must have dtype"):
        train_model(model, optimizer, loader, loader, epochs=1)


def test_evaluate_model_does_not_update_model_parameters(sample_data):
    model = MLPModel()
    parameters_before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    evaluate_model(model, sample_data)

    for before, after in zip(parameters_before, model.parameters()):
        assert torch.equal(before, after.detach())


def test_evaluate_model_does_not_update_optimizer_state(sample_data):
    model = MLPModel()
    optimizer = create_optimizer("adam", model, 0.001)

    # Initialize Adam's optimizer state.
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    state_before = {
        parameter: {
            key: value.detach().clone() if isinstance(value, torch.Tensor) else value
            for key, value in state.items()
        }
        for parameter, state in optimizer.state.items()
    }

    evaluate_model(model, sample_data)

    assert optimizer.state.keys() == state_before.keys()

    for parameter, state in optimizer.state.items():
        assert state.keys() == state_before[parameter].keys()

        for key, value in state.items():
            previous = state_before[parameter][key]

            if isinstance(value, torch.Tensor):
                assert torch.equal(previous, value)
            else:
                assert previous == value


def test_train_model_with_isolated_mock_components(monkeypatch):
    import src.trainer as trainer

    class MockModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(400, 100)

        def forward(self, features):
            return self.linear(features)

    features = torch.randn(8, 400, dtype=torch.float32)
    features[:, 100:200] = 0
    targets = torch.randint(0, 100, (8,), dtype=torch.long)

    mock_dataset = TensorDataset(features, targets)
    mock_loader = DataLoader(mock_dataset, batch_size=4)

    def mock_calculate_loss(logits, targets, visited_mask):
        return torch.nn.functional.cross_entropy(logits, targets)

    def mock_mask_visited_logits(logits, visited_mask):
        return logits

    monkeypatch.setattr(trainer, "calculate_loss", mock_calculate_loss)
    monkeypatch.setattr(trainer, "mask_visited_logits", mock_mask_visited_logits)

    model = MockModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    history = trainer.train_model(
        model,
        optimizer,
        mock_loader,
        mock_loader,
        epochs=2,
    )

    assert len(history["train_loss"]) == 2
    assert len(history["val_loss"]) == 2


@pytest.mark.parametrize(
    "optimizer_name",
    ["sgd", "sgd_momentum", "adam", "rmsprop", "adagrad"],
)
def test_each_optimizer_trains_independently(optimizer_name, sample_data):
    model = MLPModel()
    optimizer = create_optimizer(optimizer_name, model, 0.001)

    history = train_model(
        model,
        optimizer,
        sample_data,
        sample_data,
        epochs=1,
    )

    assert len(history["train_loss"]) == 1
    assert len(history["val_loss"]) == 1
    assert all(torch.isfinite(torch.tensor(v)) for v in history["train_loss"])


def test_training_updates_model_parameters(sample_data):
    model = MLPModel()

    parameters_before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    optimizer = create_optimizer("adam", model, 0.001)

    train_model(
        model,
        optimizer,
        sample_data,
        sample_data,
        epochs=1,
    )

    assert any(
        not torch.equal(before, after.detach())
        for before, after in zip(parameters_before, model.parameters())
    )


def test_evaluate_model_uses_sample_weighted_loss(monkeypatch):
    import src.trainer as trainer

    class MockModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(400, 100)

        def forward(self, features):
            return self.linear(features)

    features = torch.randn(5, 400, dtype=torch.float32)
    features[:, 100:200] = 0
    targets = torch.zeros(5, dtype=torch.long)

    dataset = TensorDataset(features, targets)
    loader = DataLoader(dataset, batch_size=3)

    batch_losses = iter([2.0, 8.0])

    def mock_calculate_loss(logits, targets, visited_mask):
        return torch.tensor(next(batch_losses))

    monkeypatch.setattr(trainer, "calculate_loss", mock_calculate_loss)
    monkeypatch.setattr(
        trainer,
        "mask_visited_logits",
        lambda logits, visited_mask: logits,
    )

    model = MockModel()
    result = trainer.evaluate_model(model, loader)

    expected_loss = ((2.0 * 3) + (8.0 * 2)) / 5

    assert result["loss"] == pytest.approx(expected_loss)


def test_training_records_metrics_and_timing(sample_data):
    model = MLPModel()
    optimizer = create_optimizer("adam", model, 0.001)

    history = train_model(
        model,
        optimizer,
        sample_data,
        sample_data,
        epochs=3,
    )

    expected_keys = {
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "epoch_time",
    }

    assert set(history.keys()) == expected_keys

    assert all(len(values) == 3 for values in history.values())

    assert all(0 <= value <= 1 for value in history["train_accuracy"])
    assert all(0 <= value <= 1 for value in history["val_accuracy"])

    assert all(
    torch.isfinite(torch.tensor(duration)).item() and duration >= 0
    for duration in history["epoch_time"]
)


def test_training_epoch_time_excludes_validation(sample_data, monkeypatch):
    import src.trainer as trainer

    model = MLPModel()
    optimizer = create_optimizer("adam", model, 0.001)

    def slow_evaluate_model(model, data_loader):
        import time
        time.sleep(0.2)
        return {"loss": 1.0, "accuracy": 0.5}

    monkeypatch.setattr(trainer, "evaluate_model", slow_evaluate_model)

    history = trainer.train_model(
        model,
        optimizer,
        sample_data,
        sample_data,
        epochs=1,
    )

    assert history["epoch_time"][0] < 0.2
