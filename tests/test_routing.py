import numpy as np
import pytest
from collections import Counter

from src.config import CONFIG
from src.data_loader import load_distance_matrix
from src.preprocessing import normalize_distance_matrix
from src.route_utils import (
    validate_route,
    calculate_route_distance
)
from src.routing import (
    nearest_neighbor,
    two_opt,
    generate_reference_routes,
    split_routes,
    generate_training_data,
    predict_route,
    _canonical_tour
)

@pytest.fixture(scope="module")
def matrix():
    return load_distance_matrix(CONFIG["data_path"])

@pytest.fixture(scope="module")
def normalized(matrix):
    return normalize_distance_matrix(matrix)

@pytest.fixture(scope="module")
def routes(matrix):
    return generate_reference_routes(matrix)

@pytest.fixture(scope="module")
def splits(routes):
    return split_routes(routes)

def test_nearest_neighbor(matrix):
    route = nearest_neighbor(matrix, 0)

    assert validate_route(route)
    assert route[0] == 0

def test_nearest_neighbor_tie_breaking():
    matrix = np.ones((4, 4))
    np.fill_diagonal(matrix, 0)

    assert nearest_neighbor(matrix, 2) == [2, 0, 1, 3, 2]

def test_invalid_start_city(matrix):
    with pytest.raises(ValueError):
        nearest_neighbor(matrix, 100)

def test_two_opt_improvement():
    matrix = np.array([
        [0, 10, 12, 15],
        [10, 0, 8, 5],
        [12, 8, 0, 25],
        [15, 5, 25, 0]
    ], dtype=np.float64)

    route = [0, 1, 2, 3, 0]
    original = route.copy()

    improved = two_opt(matrix, route)

    assert validate_route(improved, 4)
    assert improved[0] == route[0]
    assert calculate_route_distance(matrix, improved) < 58
    assert route == original

def test_two_opt_invalid_route(matrix):
    with pytest.raises(ValueError):
        two_opt(matrix, [0, 1, 0])

def test_reference_routes(routes):
    assert len(routes) == 100
    assert all(validate_route(r) for r in routes)
    assert {r[0] for r in routes} == set(range(100))

def test_reference_routes_non_worsening(matrix, routes):
    for route in routes:
        initial = nearest_neighbor(matrix, route[0])

        assert (
            calculate_route_distance(matrix, route)
            <= calculate_route_distance(matrix, initial) + 1e-8
        )

def test_equivalent_tours():
    original = [0, 1, 2, 3, 0]
    rotated = [2, 3, 0, 1, 2]
    reversed_route = [0, 3, 2, 1, 0]

    assert (
        _canonical_tour(original)
        == _canonical_tour(rotated)
        == _canonical_tour(reversed_route)
    )

def test_split_preserves_routes(routes, splits):
    train, val, test = splits

    assert train and val and test

    assert Counter(map(tuple, routes)) == Counter(
        map(tuple, train + val + test)
    )

def test_no_equivalent_tour_leakage(splits):
    train, val, test = [
        set(map(_canonical_tour, s)) for s in splits
    ]

    assert not train.intersection(val)
    assert not train.intersection(test)
    assert not val.intersection(test)

def test_reproducible_split(routes):
    assert split_routes(routes) == split_routes(routes)

def test_invalid_split_ratios(routes):
    with pytest.raises(ValueError):
        split_routes(routes, 0.90, 0.20)

def test_insufficient_groups(routes):
    with pytest.raises(ValueError):
        split_routes([routes[0]] * 3)

def test_training_data(normalized, splits):
    for subset in splits:
        X, y = generate_training_data(subset, normalized)

        assert X.shape == (len(subset) * 99, 400)
        assert y.shape == (len(subset) * 99,)

        assert X.dtype == np.float32
        assert y.dtype == np.int64

        assert np.all(np.isfinite(X))
        assert np.all((X >= 0) & (X <= 1))
        assert np.all((y >= 0) & (y < 100))

        assert np.all(
            X[np.arange(len(y)), 100 + y] == 0
        )

def test_empty_training_routes(normalized):
    with pytest.raises(ValueError):
        generate_training_data([], normalized)

def test_predict_route(normalized):

    def predictor(features):
        assert features.shape == (400,)
        assert features.dtype == np.float32

        return np.ones(100, dtype=np.float32)

    route = predict_route(predictor, normalized, 5)

    expected = [5] + [
        city for city in range(100) if city != 5
    ] + [5]

    assert validate_route(route)
    assert route == expected

@pytest.mark.parametrize("scores", [
    np.zeros(99, dtype=np.float32),
    np.zeros(100, dtype=np.float64),
    np.full(100, np.nan, dtype=np.float32),
    np.full(100, np.inf, dtype=np.float32),
    [0.0] * 100
])
def test_invalid_predictor_output(normalized, scores):
    with pytest.raises(ValueError):
        predict_route(lambda features: scores, normalized, 0)

def test_prediction_scores_not_modified(normalized):
    scores = np.ones(100, dtype=np.float32)
    original = scores.copy()

    predict_route(lambda features: scores, normalized, 0)

    assert np.array_equal(scores, original)
