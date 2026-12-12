
import pandas as pd
import pytest

from app.ml.datasets.ingestion import (
    DatasetIngestionError,
    load_dataset,
)


def test_load_valid_csv(tmp_path):
    file_path = tmp_path / "customers.csv"
    file_path.write_text(
        "age,income\n25,40000\n30,60000\n",
        encoding="utf-8",
    )

    dataframe = load_dataset(file_path)

    assert isinstance(dataframe, pd.DataFrame)
    assert dataframe.shape == (2, 2)
    assert list(dataframe.columns) == ["age", "income"]


def test_missing_file_raises_error(tmp_path):
    with pytest.raises(DatasetIngestionError):
        load_dataset(tmp_path / "missing.csv")


def test_unsupported_format_raises_error(tmp_path):
    file_path = tmp_path / "data.json"
    file_path.write_text('{"age": 25}', encoding="utf-8")

    with pytest.raises(DatasetIngestionError):
        load_dataset(file_path)


def test_empty_dataset_raises_error(tmp_path):
    file_path = tmp_path / "empty.csv"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(DatasetIngestionError):
        load_dataset(file_path)


def test_maximum_rows_enforced(tmp_path):
    file_path = tmp_path / "large.csv"
    file_path.write_text(
        "age\n20\n25\n30\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetIngestionError):
        load_dataset(file_path, max_rows=2)


def test_duplicate_columns_rejected(tmp_path):
    file_path = tmp_path / "duplicate.csv"
    file_path.write_text(
        "age,age\n20,30\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetIngestionError):
        load_dataset(file_path)

