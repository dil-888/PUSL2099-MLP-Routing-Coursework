import numpy as np
import pandas as pd
import pytest

from src.config import CONFIG
from src.data_loader import load_distance_matrix


def test_load_valid_matrix():
    matrix = load_distance_matrix(CONFIG["data_path"])

    assert isinstance(matrix, np.ndarray)
    assert matrix.shape == (100, 100)
    assert matrix.dtype == np.float64


def test_missing_file(tmp_path):
    missing_file = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_distance_matrix(str(missing_file))


def test_invalid_city_labels(tmp_path):
    dataframe = pd.read_csv(CONFIG["data_path"], index_col=0)

    dataframe = dataframe.rename(index={"City_0": "Invalid_City"})

    file_path = tmp_path / "invalid_labels.csv"
    dataframe.to_csv(file_path)

    with pytest.raises(ValueError):
        load_distance_matrix(str(file_path))


def test_non_numeric_values(tmp_path):
    dataframe = pd.read_csv(CONFIG["data_path"], index_col=0)
    dataframe = dataframe.astype(object)

    dataframe.iloc[0, 1] = "invalid"

    file_path = tmp_path / "invalid_values.csv"
    dataframe.to_csv(file_path)

    with pytest.raises(ValueError):
        load_distance_matrix(str(file_path))
