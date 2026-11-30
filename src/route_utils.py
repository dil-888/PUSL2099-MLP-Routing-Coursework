import numpy as np

from src.preprocessing import validate_distance_matrix


def validate_route(
    route: list[int],
    num_cities: int = 100
) -> bool:
    """Check whether a route is a valid complete tour."""

    if not isinstance(route, list):
        return False

    if num_cities < 1:
        return False

    if len(route) != num_cities + 1:
        return False

    for city in route:
        if (
            not isinstance(city, (int, np.integer))
            or isinstance(city, (bool, np.bool_))
            or not 0 <= city < num_cities
        ):
            return False

    if route[0] != route[-1]:
        return False

    if set(route[:-1]) != set(range(num_cities)):
        return False

    return True

def calculate_route_distance(
    matrix: np.ndarray,
    route: list[int]
) -> float:
    """Calculate the total distance of a valid complete tour."""

    if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
        raise ValueError("Invalid distance matrix.")

    num_cities = matrix.shape[0]

    if num_cities == 0:
        raise ValueError("Distance matrix cannot be empty.")

    validate_distance_matrix(matrix, num_cities)

    if not validate_route(route, num_cities):
        raise ValueError("Invalid route.")

    total_distance = 0.0

    for i in range(len(route) - 1):
        current_city = route[i]
        next_city = route[i + 1]

        total_distance += float(matrix[current_city, next_city])

    return total_distance

def evaluate_route(
    matrix: np.ndarray,
    predicted_route: list[int],
    reference_route: list[int]
) -> dict:
    """Compare a predicted route with a reference route."""

    reference_distance = calculate_route_distance(
        matrix, reference_route
    )

    num_cities = matrix.shape[0]

    if not validate_route(predicted_route, num_cities):
        return {
            "is_valid": False,
            "predicted_distance": None,
            "reference_distance": reference_distance,
            "distance_gap": None,
            "relative_gap_percent": None
        }

    if predicted_route[0] != reference_route[0]:
        raise ValueError("Routes must have the same starting city.")

    predicted_distance = calculate_route_distance(
        matrix, predicted_route
    )

    distance_gap = predicted_distance - reference_distance

    if reference_distance == 0:
        relative_gap_percent = None
    else:
        relative_gap_percent = (
            distance_gap / reference_distance
        ) * 100

    return {
        "is_valid": True,
        "predicted_distance": predicted_distance,
        "reference_distance": reference_distance,
        "distance_gap": distance_gap,
        "relative_gap_percent": relative_gap_percent
    }

