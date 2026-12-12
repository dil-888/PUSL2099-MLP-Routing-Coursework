import numpy as np


def validate_distance_matrix(
    matrix: np.ndarray,
    expected_cities: int = 100
) -> None:
    """Validate the structure and values of a distance matrix."""

    if not isinstance(matrix, np.ndarray):
        raise ValueError("Distance matrix must be a NumPy array.")

    if matrix.shape != (expected_cities, expected_cities):
        raise ValueError("Invalid distance matrix shape.")

    if matrix.dtype.kind not in "iuf":
        raise ValueError("Distance values must be real numbers.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Distance matrix contains non-finite values.")

    if np.any(matrix < 0):
        raise ValueError("Distance matrix contains negative values.")

    if not np.all(np.diag(matrix) == 0):
        raise ValueError("Diagonal values must be zero.")

    if not np.allclose(matrix, matrix.T, rtol=0, atol=1e-8):
        raise ValueError("Distance matrix must be symmetric.")


def normalize_distance_matrix(
    matrix: np.ndarray
) -> np.ndarray:
    """Normalize distances using the maximum distance value."""

    validate_distance_matrix(matrix)

    max_distance = np.max(matrix)

    if max_distance == 0:
        raise ValueError("Maximum distance cannot be zero.")

    normalized_matrix = matrix / max_distance

    return normalized_matrix.astype(np.float32)

def encode_state(
    current_city: int,
    visited: np.ndarray,
    normalized_matrix: np.ndarray,
    start_city: int
) -> np.ndarray:
    """Encode a routing state into a 400-feature vector."""

    num_cities = 100

    validate_distance_matrix(normalized_matrix)

    if np.any(normalized_matrix > 1):
        raise ValueError("Normalized distances must be between 0 and 1.")

    for city in (current_city, start_city):
        if (
            not isinstance(city, (int, np.integer))
            or isinstance(city, (bool, np.bool_))
            or not 0 <= city < num_cities
        ):
            raise ValueError("Invalid city index.")

    if not isinstance(visited, np.ndarray):
        raise ValueError("Visited mask must be a NumPy array.")

    if visited.shape != (num_cities,):
        raise ValueError("Invalid visited mask shape.")

    if not np.all(np.isin(visited, [0, 1])):
        raise ValueError("Visited mask must contain binary values.")

    if not visited[current_city] or not visited[start_city]:
        raise ValueError("Current and starting cities must be visited.")

    if np.all(visited):
        raise ValueError("No unvisited cities remain.")

    current_vector = np.zeros(num_cities, dtype=np.float32)
    current_vector[current_city] = 1.0

    start_vector = np.zeros(num_cities, dtype=np.float32)
    start_vector[start_city] = 1.0

    features = np.concatenate([
        current_vector,
        visited.astype(np.float32),
        normalized_matrix[current_city],
        start_vector
    ])

    return features.astype(np.float32)


