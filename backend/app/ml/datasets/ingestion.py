from pathlib import Path
import pandas as pd
import csv


class DatasetIngestionError(Exception):
    """Raised when a dataset cannot be loaded safely."""

SUPPORTED_EXTENSIONS = {".csv"}


def load_dataset(
    file_path: str | Path,
    max_rows: int = 1_000_000,
) -> pd.DataFrame:
    """
    Load a CSV dataset into a pandas DataFrame.
    This initial implementation supports local CSV files.
    Upload authorization, storage isolation and file-size enforcement will be handled by the API/service layer.
    """

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise DatasetIngestionError("Dataset file does not exist.")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise DatasetIngestionError("Unsupported dataset format.")

    if max_rows <= 0:
        raise DatasetIngestionError("max_rows must be positive.")


    # Check original CSV headers before Pandas modifies them
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)
            headers = next(reader, [])

            if len(headers) != len(set(headers)):
                raise DatasetIngestionError(
                    "Dataset contains duplicate column names."
                )

    except (OSError, UnicodeError, csv.Error) as exc:
        raise DatasetIngestionError(
            "Unable to read dataset headers."
        ) from exc

    try:
        dataframe = pd.read_csv(
            path,
            nrows=max_rows + 1,
        )
    except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as exc:
        raise DatasetIngestionError(
            "Unable to parse the dataset."
        ) from exc

    if len(dataframe) > max_rows:
        raise DatasetIngestionError(
            f"Dataset exceeds the maximum of {max_rows} rows."
        )

    if dataframe.empty:
        raise DatasetIngestionError("Dataset is empty.")

    if len(dataframe.columns) == 0:
        raise DatasetIngestionError("Dataset has no columns.")

    if not all(isinstance(column, str) for column in dataframe.columns):
        raise DatasetIngestionError("Dataset column names must be strings.")

    if dataframe.columns.duplicated().any():
        raise DatasetIngestionError("Dataset contains duplicate column names.")

    return dataframe
 

    