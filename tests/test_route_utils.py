import numpy as np
import pytest

from src.route_utils import (
    validate_route,
    calculate_route_distance,
    evaluate_route
)


@pytest.fixture
def matrix():
    return np.array([
        [0, 10, 12, 15],
        [10, 0, 8, 5],
        [12, 8, 0, 25],
        [15, 5, 25, 0]
    ], dtype=np.float64)


def test_valid_route():
    assert validate_route([0, 1, 2, 3, 0], 4) is True


def test_valid_100_city_route():
    route = list(range(100)) + [0]
    assert validate_route(route) is True


@pytest.mark.parametrize("route", [
    [0, 1, 2, 0],
    [0, 1, 1, 3, 0],
    [0, 1, 2, 3, 1],
    [0, 1, 2, 4, 0],
    [0, 1, 2, -1, 0],
    [0, 1, 2, 3.0, 0]
])
def test_invalid_routes(route):
    assert validate_route(route, 4) is False


def test_route_distance(matrix):
    route = [0, 1, 2, 3, 0]

    assert calculate_route_distance(matrix, route) == 58.0


def test_invalid_route_distance(matrix):
    with pytest.raises(ValueError):
        calculate_route_distance(matrix, [0, 1, 1, 3, 0])


def test_positive_distance_gap(matrix):
    result = evaluate_route(
        matrix,
        [0, 1, 2, 3, 0],
        [0, 2, 1, 3, 0]
    )

    assert result["is_valid"] is True
    assert result["predicted_distance"] == 58.0
    assert result["reference_distance"] == 40.0
    assert result["distance_gap"] == 18.0
    assert result["relative_gap_percent"] == pytest.approx(45.0)


def test_negative_distance_gap(matrix):
    result = evaluate_route(
        matrix,
        [0, 2, 1, 3, 0],
        [0, 1, 2, 3, 0]
    )

    assert result["distance_gap"] == -18.0
    assert result["relative_gap_percent"] < 0


def test_equal_distance(matrix):
    route = [0, 1, 2, 3, 0]
    result = evaluate_route(matrix, route, route)

    assert result["distance_gap"] == 0.0
    assert result["relative_gap_percent"] == 0.0


def test_invalid_predicted_route(matrix):
    result = evaluate_route(
        matrix,
        [0, 1, 1, 3, 0],
        [0, 1, 2, 3, 0]
    )

    assert result["is_valid"] is False
    assert result["predicted_distance"] is None
    assert result["reference_distance"] == 58.0
    assert result["distance_gap"] is None
    assert result["relative_gap_percent"] is None


def test_invalid_reference_route(matrix):
    with pytest.raises(ValueError):
        evaluate_route(
            matrix,
            [0, 1, 2, 3, 0],
            [0, 1, 1, 3, 0]
        )


def test_different_starting_cities(matrix):
    with pytest.raises(ValueError):
        evaluate_route(
            matrix,
            [0, 1, 2, 3, 0],
            [1, 2, 3, 0, 1]
        )


def test_zero_reference_distance():
    matrix = np.zeros((4, 4))
    route = [0, 1, 2, 3, 0]

    result = evaluate_route(matrix, route, route)

    assert result["reference_distance"] == 0.0
    assert result["relative_gap_percent"] is None


def test_inputs_not_modified(matrix):
    original_matrix = matrix.copy()

    predicted = [0, 1, 2, 3, 0]
    reference = [0, 2, 1, 3, 0]

    original_predicted = predicted.copy()
    original_reference = reference.copy()

    evaluate_route(matrix, predicted, reference)

    assert np.array_equal(matrix, original_matrix)
    assert predicted == original_predicted
    assert reference == original_reference
