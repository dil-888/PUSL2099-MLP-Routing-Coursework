import pytest
import torch

from src.loss import calculate_loss, mask_visited_logits


def test_mask_visited_logits_preserves_available_scores():
    logits = torch.ones((1, 100), dtype=torch.float32)
    visited_mask = torch.zeros((1, 100), dtype=torch.bool)
    visited_mask[0, 0] = True

    masked_logits = mask_visited_logits(logits, visited_mask)

    assert torch.isneginf(masked_logits[visited_mask]).all().item()
    assert torch.equal(masked_logits[~visited_mask], logits[~visited_mask])


def test_calculate_loss_returns_scalar_and_supports_backward():
    logits = torch.zeros((1, 100), dtype=torch.float32, requires_grad=True)
    visited_mask = torch.zeros((1, 100), dtype=torch.bool)
    visited_mask[0, 0] = True
    targets = torch.tensor([1], dtype=torch.long)

    loss = calculate_loss(logits, targets, visited_mask)
    loss.backward()

    assert loss.ndim == 0
    assert torch.isfinite(loss).item()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all().item()
    assert logits.grad[0, 0].item() == 0.0
    assert logits.grad[0, 1].item() < 0.0


@pytest.mark.parametrize(
    ("target", "visited_cities", "error_message"),
    [
        (-1, slice(0, 1), "between 0 and 99"),
        (100, slice(0, 1), "between 0 and 99"),
        (0, slice(0, 1), "must be an unvisited city"),
        (1, slice(None), "at least one unvisited city"),
    ],
)
def test_calculate_loss_rejects_invalid_states(
    target, visited_cities, error_message
):
    logits = torch.zeros((1, 100), dtype=torch.float32)
    visited_mask = torch.zeros((1, 100), dtype=torch.bool)
    visited_mask[0, visited_cities] = True
    targets = torch.tensor([target], dtype=torch.long)

    with pytest.raises(ValueError, match=error_message):
        calculate_loss(logits, targets, visited_mask)


@pytest.mark.parametrize(
    ("parameter", "invalid_value"),
    [
        pytest.param(
            "logits", torch.zeros((1, 99), dtype=torch.float32), id="logits-shape"
        ),
        pytest.param(
            "logits", torch.zeros((1, 100), dtype=torch.float64), id="logits-dtype"
        ),
        pytest.param(
            "visited_mask", torch.zeros((1, 99), dtype=torch.bool), id="mask-shape"
        ),
        pytest.param(
            "visited_mask", torch.zeros((1, 100), dtype=torch.int64), id="mask-dtype"
        ),
        pytest.param(
            "targets", torch.tensor([[0]], dtype=torch.long), id="targets-shape"
        ),
        pytest.param(
            "targets", torch.tensor([0], dtype=torch.int32), id="targets-dtype"
        ),
    ],
)
def test_calculate_loss_rejects_invalid_shapes_and_dtypes(parameter, invalid_value):
    inputs = {
        "logits": torch.zeros((1, 100), dtype=torch.float32),
        "visited_mask": torch.zeros((1, 100), dtype=torch.bool),
        "targets": torch.tensor([0], dtype=torch.long),
    }
    inputs[parameter] = invalid_value

    with pytest.raises(ValueError):
        calculate_loss(**inputs)