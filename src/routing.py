from typing import Callable

import numpy as np

from src.preprocessing import (
    validate_distance_matrix,
    encode_state
)
from src.route_utils import validate_route


def nearest_neighbor(
    matrix: np.ndarray,
    start_city: int
) -> list[int]:
    """Generate a complete tour using the nearest neighbor algorithm."""

    if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
        raise ValueError("Invalid distance matrix.")

    num_cities = matrix.shape[0]

    if num_cities == 0:
        raise ValueError("Distance matrix cannot be empty.")

    validate_distance_matrix(matrix, num_cities)

    if (
        not isinstance(start_city, (int, np.integer))
        or isinstance(start_city, (bool, np.bool_))
        or not 0 <= start_city < num_cities
    ):
        raise ValueError("Invalid starting city.")

    start_city = int(start_city)

    route = [start_city]
    unvisited = set(range(num_cities))
    unvisited.remove(start_city)

    current_city = start_city

    while unvisited:
        next_city = min(
            unvisited,
            key=lambda city: (matrix[current_city, city], city)
        )

        route.append(next_city)
        unvisited.remove(next_city)
        current_city = next_city

    route.append(start_city)

    return route

def two_opt(
    matrix: np.ndarray,
    route: list[int]
) -> list[int]:
    """Improve a complete tour using the 2-opt algorithm."""

    if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
        raise ValueError("Invalid distance matrix.")

    num_cities = matrix.shape[0]

    if num_cities == 0:
        raise ValueError("Distance matrix cannot be empty.")

    validate_distance_matrix(matrix, num_cities)

    if not validate_route(route, num_cities):
        raise ValueError("Invalid route.")

    best_route = route.copy()

    tolerance = 1e-8
    improved = True

    while improved:
        improved = False

        for i in range(1, num_cities - 1):
            for j in range(i + 1, num_cities):

                a = best_route[i - 1]
                b = best_route[i]
                c = best_route[j]
                d = best_route[j + 1]

                old_distance = (
                    float(matrix[a, b])
                    + float(matrix[c, d])
                )

                new_distance = (
                    float(matrix[a, c])
                    + float(matrix[b, d])
                )

                if old_distance - new_distance > tolerance:

                    best_route[i:j + 1] = (
                        best_route[i:j + 1][::-1]
                    )

                    improved = True

    return best_route

def generate_reference_routes(
    matrix: np.ndarray
) -> list[list[int]]:
    """Generate one improved reference tour per starting city."""

    validate_distance_matrix(matrix)

    num_cities = matrix.shape[0]
    reference_routes = []

    for start_city in range(num_cities):

        initial_route = nearest_neighbor(
            matrix, start_city
        )

        improved_route = two_opt(
            matrix, initial_route
        )

        reference_routes.append(improved_route)

    return reference_routes

def _canonical_tour(route: list[int]) -> tuple[int, ...]:
    """Represent equivalent rotations and reversals identically."""

    tour = route[:-1]

    min_index = tour.index(min(tour))
    forward = tour[min_index:] + tour[:min_index]

    backward = [forward[0]] + forward[1:][::-1]

    return min(tuple(forward), tuple(backward))

def split_routes(
    routes: list[list[int]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42
) -> tuple[
    list[list[int]],
    list[list[int]],
    list[list[int]]
]:
    """Split complete tours without separating equivalent groups."""

    test_ratio = 1.0 - train_ratio - val_ratio

    if not all(
        np.isfinite(ratio) and 0 < ratio < 1
        for ratio in (train_ratio, val_ratio, test_ratio)
    ):
        raise ValueError("Invalid dataset split ratios.")

    if not isinstance(routes, list) or not routes:
        raise ValueError("Reference routes cannot be empty.")

    groups = {}

    for route in routes:
        if not validate_route(route):
            raise ValueError("Invalid reference route.")

        key = _canonical_tour(route)

        if key not in groups:
            groups[key] = []

        groups[key].append(route)

    if len(groups) < 3:
        raise ValueError("Insufficient distinct tour groups.")

    grouped_routes = list(groups.values())

    rng = np.random.default_rng(seed)
    rng.shuffle(grouped_routes)

    grouped_routes.sort(key=len, reverse=True)

    total_routes = len(routes)

    targets = [
        total_routes * train_ratio,
        total_routes * val_ratio,
        total_routes * test_ratio
    ]

    splits = [[], [], []]

    for index, group in enumerate(grouped_routes):

        remaining_groups = len(grouped_routes) - index

        empty_splits = [
            i for i in range(3) if not splits[i]
        ]

        if remaining_groups == len(empty_splits):
            candidates = empty_splits
        else:
            candidates = range(3)

        split_index = max(
            candidates,
            key=lambda i: targets[i] - len(splits[i])
        )

        splits[split_index].extend(
            route.copy() for route in group
        )

    return splits[0], splits[1], splits[2]

def generate_training_data(
    routes: list[list[int]],
    normalized_matrix: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Generate classification features and next-city labels."""

    validate_distance_matrix(normalized_matrix)

    if np.any(normalized_matrix > 1):
        raise ValueError("Invalid normalized distance matrix.")

    if not isinstance(routes, list) or not routes:
        raise ValueError("Routes cannot be empty.")

    num_cities = normalized_matrix.shape[0]

    features = []
    targets = []

    for route in routes:

        if not validate_route(route, num_cities):
            raise ValueError("Invalid reference route.")

        start_city = route[0]

        visited = np.zeros(num_cities, dtype=bool)
        visited[start_city] = True

        for i in range(num_cities - 1):

            current_city = route[i]
            next_city = route[i + 1]

            state = encode_state(
                current_city,
                visited,
                normalized_matrix,
                start_city
            )

            features.append(state)
            targets.append(next_city)

            visited[next_city] = True

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(targets, dtype=np.int64)

    return X, y

def predict_route(
    predictor: Callable[[np.ndarray], np.ndarray],
    normalized_matrix: np.ndarray,
    start_city: int
) -> list[int]:
    """Generate a complete tour using model prediction scores."""

    validate_distance_matrix(normalized_matrix)

    if np.any(normalized_matrix > 1):
        raise ValueError("Invalid normalized distance matrix.")

    if not callable(predictor):
        raise ValueError("Predictor must be callable.")

    num_cities = normalized_matrix.shape[0]

    if (
        not isinstance(start_city, (int, np.integer))
        or isinstance(start_city, (bool, np.bool_))
        or not 0 <= start_city < num_cities
    ):
        raise ValueError("Invalid starting city.")

    start_city = int(start_city)

    route = [start_city]

    visited = np.zeros(num_cities, dtype=bool)
    visited[start_city] = True

    current_city = start_city

    for _ in range(num_cities - 1):

        features = encode_state(
            current_city,
            visited,
            normalized_matrix,
            start_city
        )

        scores = predictor(features)

        if not isinstance(scores, np.ndarray):
            raise ValueError("Predictor must return a NumPy array.")

        if scores.shape != (num_cities,):
            raise ValueError("Invalid prediction score shape.")

        if scores.dtype != np.float32:
            raise ValueError("Prediction scores must be float32.")

        if not np.all(np.isfinite(scores)):
            raise ValueError("Prediction scores must be finite.")

        masked_scores = scores.copy()
        masked_scores[visited] = -np.inf

        next_city = int(np.argmax(masked_scores))

        route.append(next_city)
        visited[next_city] = True
        current_city = next_city

    route.append(start_city)

    return route
