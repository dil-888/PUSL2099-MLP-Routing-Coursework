import numpy as np
import pytest
import torch

from src.mlp_model import MLPModel, predict_scores


def test_forward_returns_expected_shape_and_dtype():
    model = MLPModel()
    features = torch.zeros((2, 400), dtype=torch.float32)

    logits = model(features)

    assert logits.shape == (2, 100)
    assert logits.dtype == torch.float32


@pytest.mark.parametrize("training", [True, False])
def test_predict_scores_returns_finite_scores_and_restores_mode(training):
    model = MLPModel()
    model.train(training)
    features = np.zeros(400, dtype=np.float32)

    scores = predict_scores(model, features)

    assert scores.shape == (100,)
    assert scores.dtype == np.float32
    assert np.isfinite(scores).all()
    assert model.training == training


def test_predict_scores_rejects_invalid_feature_shape():
    model = MLPModel()
    features = np.zeros((1, 400), dtype=np.float32)

    with pytest.raises(ValueError):
        predict_scores(model, features)


def test_predict_scores_rejects_non_finite_output_and_restores_mode():
    model = MLPModel()
    model.train()
    with torch.no_grad():
        model.network[-1].bias.fill_(float("nan"))

    features = np.zeros(400, dtype=np.float32)

    with pytest.raises(FloatingPointError):
        predict_scores(model, features)

    assert model.training