import numpy as np
import pytest

from src.config import CONFIG
from src.data_loader import load_distance_matrix
from src.preprocessing import (
    validate_distance_matrix,
    normalize_distance_matrix,
    encode_state
)


@pytest.fixture
def matrix():
    return load_distance_matrix(CONFIG["data_path"])


def test_valid_matrix(matrix):
    assert validate_distance_matrix(matrix) is None


def test_invalid_shape():
    with pytest.raises(ValueError):
        validate_distance_matrix(np.zeros((10, 10)))


def test_negative_distance(matrix):
    matrix[0, 1] = -5

    with pytest.raises(ValueError):
        validate_distance_matrix(matrix)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_values(matrix, value):
    matrix[0, 1] = value

    with pytest.raises(ValueError):
        validate_distance_matrix(matrix)


def test_invalid_diagonal(matrix):
    matrix[0, 0] = 5

    with pytest.raises(ValueError):
        validate_distance_matrix(matrix)


def test_asymmetric_matrix(matrix):
    matrix[0, 1] += 10

    with pytest.raises(ValueError):
        validate_distance_matrix(matrix)


def test_normalization(matrix):
    original = matrix.copy()
    normalized = normalize_distance_matrix(matrix)

    assert normalized.shape == (100, 100)
    assert normalized.dtype == np.float32
    assert np.min(normalized) == 0
    assert np.max(normalized) == 1
    assert np.allclose(normalized, original / original.max())
    assert np.array_equal(matrix, original)


def test_zero_normalization():
    with pytest.raises(ValueError):
        normalize_distance_matrix(np.zeros((100, 100)))


def test_encode_state(matrix):
    normalized = normalize_distance_matrix(matrix)

    visited = np.zeros(100, dtype=bool)
    visited[[0, 5]] = True

    features = encode_state(5, visited, normalized, 0)

    assert features.shape == (400,)
    assert features.dtype == np.float32

    current_vector = np.zeros(100)
    current_vector[5] = 1

    start_vector = np.zeros(100)
    start_vector[0] = 1

    assert np.array_equal(features[:100], current_vector)
    assert np.array_equal(features[100:200], visited)
    assert np.array_equal(features[200:300], normalized[5])
    assert np.array_equal(features[300:400], start_vector)


def test_invalid_city(matrix):
    normalized = normalize_distance_matrix(matrix)
    visited = np.zeros(100, dtype=bool)
    visited[0] = True

    with pytest.raises(ValueError):
        encode_state(100, visited, normalized, 0)


def test_invalid_visited_mask(matrix):
    normalized = normalize_distance_matrix(matrix)

    with pytest.raises(ValueError):
        encode_state(0, np.zeros(10), normalized, 0)


def test_current_city_not_visited(matrix):
    normalized = normalize_distance_matrix(matrix)
    visited = np.zeros(100, dtype=bool)
    visited[0] = True

    with pytest.raises(ValueError):
        encode_state(5, visited, normalized, 0)


def test_all_cities_visited(matrix):
    normalized = normalize_distance_matrix(matrix)
    visited = np.ones(100, dtype=bool)

    with pytest.raises(ValueError):
        encode_state(5, visited, normalized, 0)
