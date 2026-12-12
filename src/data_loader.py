import numpy as np
import pandas as pd


def load_distance_matrix(file_path: str) -> np.ndarray:
    """Load the original distance matrix from a CSV file."""

    try:
        dataframe = pd.read_csv(file_path, index_col=0)

    except (FileNotFoundError, OSError):
        raise

    except (ValueError, pd.errors.ParserError) as error:
        raise ValueError("Invalid CSV content.") from error

    expected_labels = [f"City_{i}" for i in range(100)]

    if (
        dataframe.index.tolist() != expected_labels
        or dataframe.columns.tolist() != expected_labels
    ):
        raise ValueError("Incorrect city labels or city order.")

    try:
        matrix = dataframe.to_numpy(dtype=np.float64)

    except (ValueError, TypeError) as error:
        raise ValueError("Distance values must be numerical.") from error

    return matrix
