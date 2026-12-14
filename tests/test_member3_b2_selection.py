import pytest

from experiments.member3_b2.selection_policy import (
    select_best_configuration,
    select_best_epoch,
)


def test_select_best_epoch_prefers_accuracy_over_loss():
    history = {
        "val_accuracy": [0.8, 0.9, 0.85],
        "val_loss": [0.2, 0.4, 0.1],
    }

    selected = select_best_epoch(history)

    assert selected == {
        "best_validation_epoch": 2,
        "best_validation_accuracy": 0.9,
        "best_validation_loss": 0.4,
    }


def test_select_best_epoch_uses_loss_to_break_accuracy_tie():
    history = {
        "val_accuracy": [0.9, 0.9, 0.8],
        "val_loss": [0.3, 0.2, 0.1],
    }

    selected = select_best_epoch(history)

    assert selected["best_validation_epoch"] == 2
    assert selected["best_validation_accuracy"] == 0.9
    assert selected["best_validation_loss"] == 0.2


@pytest.mark.parametrize(
    "history",
    [
        {},
        {"val_accuracy": [], "val_loss": []},
        {"val_accuracy": [0.5], "val_loss": []},
    ],
)
def test_select_best_epoch_rejects_missing_or_mismatched_metrics(history):
    with pytest.raises(ValueError):
        select_best_epoch(history)


def test_select_best_configuration_prefers_accuracy_over_loss():
    configurations = [
        {"name": "low-loss", "best_validation_accuracy": 0.8,
         "best_validation_loss": 0.1},
        {"name": "high-accuracy", "best_validation_accuracy": 0.9,
         "best_validation_loss": 0.4},
    ]

    selected = select_best_configuration(configurations)

    assert selected["name"] == "high-accuracy"


def test_select_best_configuration_uses_loss_to_break_accuracy_tie():
    configurations = [
        {"name": "higher-loss", "best_validation_accuracy": 0.9,
         "best_validation_loss": 0.3},
        {"name": "lower-loss", "best_validation_accuracy": 0.9,
         "best_validation_loss": 0.2},
    ]

    selected = select_best_configuration(configurations)

    assert selected["name"] == "lower-loss"


def test_select_best_configuration_rejects_empty_input():
    with pytest.raises(ValueError):
        select_best_configuration([])
