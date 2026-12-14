"""Run the approved Member 3 Category C optimizer comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.main import run_pipeline


CONFIG_PATH = Path(__file__).with_name("final_experiment_config.json")
EXPECTED_RESULTS_DIR = PROJECT_ROOT / "results" / "member3_final"


def main() -> None:
    with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        settings = json.load(config_file)
    settings["hidden_sizes"] = tuple(settings["hidden_sizes"])

    configured_results_dir = Path(settings["results_dir"])
    if not configured_results_dir.is_absolute():
        configured_results_dir = PROJECT_ROOT / configured_results_dir
    if configured_results_dir.resolve() != EXPECTED_RESULTS_DIR.resolve():
        raise ValueError("Final results must be written to results/member3_final.")
    if EXPECTED_RESULTS_DIR.exists() and any(EXPECTED_RESULTS_DIR.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing results: {EXPECTED_RESULTS_DIR}"
        )

    results = run_pipeline(settings)

    rows = results["benchmark_summary"]
    failed = [row for row in rows if row["status"] != "success"]
    if len(rows) != 5 or failed:
        raise RuntimeError(
            "The final comparison must complete all five optimizer runs; "
            f"failed rows: {failed}"
        )

    for row in rows:
        print(
            f"{row['optimizer']}: final test accuracy={row['test_accuracy']:.6f}, "
            f"final test loss={row['test_loss']:.6f}, "
            f"route validity={row['route_validity_rate']:.3f}"
        )
    print(f"Final results saved to {EXPECTED_RESULTS_DIR}")


if __name__ == "__main__":
    main()
