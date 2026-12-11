"""Build datasets, run the optimizer benchmark, and save its outputs."""

from __future__ import annotations

import copy
from pathlib import Path

from src.benchmark import run_benchmark, save_benchmark_results
from src.config import CONFIG
from src.data_loader import load_distance_matrix
from src.preprocessing import normalize_distance_matrix, validate_distance_matrix
from src.routing import generate_reference_routes, generate_training_data, split_routes
from src.visualization import generate_all_plots


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _canonical_tour(route: list[int]) -> tuple[int, ...]:
    tour = route[:-1]
    pivot = tour.index(min(tour))
    forward = tour[pivot:] + tour[:pivot]
    reverse = [forward[0], *reversed(forward[1:])]
    return min(tuple(forward), tuple(reverse))


def run_pipeline(config: dict | None = None) -> dict:
    """Prepare shared data splits and run the configured experiments."""

    settings = copy.deepcopy(CONFIG if config is None else config)
    required = ("data_path", "results_dir", "train_ratio", "val_ratio", "random_seed")
    missing = [key for key in required if key not in settings]
    if missing:
        raise ValueError(f"Missing configuration values: {', '.join(missing)}.")

    distance_matrix = load_distance_matrix(str(_project_path(settings["data_path"])))
    validate_distance_matrix(distance_matrix)
    normalized_matrix = normalize_distance_matrix(distance_matrix)
    reference_routes = generate_reference_routes(distance_matrix)
    train_routes, val_routes, test_routes = split_routes(
        reference_routes,
        train_ratio=settings["train_ratio"],
        val_ratio=settings["val_ratio"],
        seed=settings["random_seed"],
    )

    datasets = {}
    for split_name, routes in (
        ("train", train_routes),
        ("val", val_routes),
        ("test", test_routes),
    ):
        features, targets = generate_training_data(routes, normalized_matrix)
        datasets[split_name] = (features, targets)

    results = run_benchmark(
        distance_matrix,
        normalized_matrix,
        datasets,
        test_routes,
        settings,
    )
    results["experiment_config"]["dataset_split_counts"] = {
        name: {
            "routes": len(routes),
            "distinct_route_groups": len({_canonical_tour(route) for route in routes}),
            "samples": len(datasets[name][1]),
        }
        for name, routes in (
            ("train", train_routes),
            ("val", val_routes),
            ("test", test_routes),
        )
    }
    output_dir = _project_path(settings["results_dir"])
    save_benchmark_results(results, str(output_dir))
    generate_all_plots(str(output_dir))
    return results


def main() -> None:
    results = run_pipeline()
    for row in results["benchmark_summary"]:
        print(
            f"{row['optimizer']}: {row['status']}"
            + (f" ({row['error_message']})" if row["error_message"] else "")
        )


if __name__ == "__main__":
    main()
