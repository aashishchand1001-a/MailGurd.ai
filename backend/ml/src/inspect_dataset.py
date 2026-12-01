"""Inspect the raw SMS spam dataset without changing it.

Run this module from the ``ml`` directory:

    uv run python src/inspect_dataset.py
"""

from pathlib import Path

import pandas as pd


ML_DIRECTORY = Path(__file__).resolve().parent.parent
RAW_DATASET_PATH = ML_DIRECTORY / "data" / "raw" / "spam_dataset.csv"


def find_column(dataframe: pd.DataFrame, expected_name: str) -> str | None:
    """Return an exact or case-insensitive match for a dataset column."""
    if expected_name in dataframe.columns:
        return expected_name

    normalized_expected_name = expected_name.strip().lower()
    for column_name in dataframe.columns:
        if str(column_name).strip().lower() == normalized_expected_name:
            return str(column_name)

    return None


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load the CSV using the encoding used by the SMS Spam Collection."""
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}. "
            "Place spam_dataset.csv in ml/data/raw/."
        )

    return pd.read_csv(dataset_path, encoding="latin-1")


def print_section_heading(heading: str) -> None:
    """Print a consistent section heading."""
    print(f"\n{'=' * 72}")
    print(heading)
    print("=" * 72)


def inspect_dataset(dataframe: pd.DataFrame) -> None:
    """Print a structured inspection report for a pandas DataFrame."""
    print_section_heading("MAILGUARD AI - DATASET INSPECTION")

    print("\nDataset Overview")
    print("-" * 72)
    print("Dataset: SMS Spam Collection")
    print(f"Dimensions: {dataframe.shape[0]} rows, {dataframe.shape[1]} columns")

    print("\nColumn Information")
    print("-" * 72)
    print("Column names:")
    for column_name in dataframe.columns:
        print(f"  - {column_name}")

    print("\nFirst Five Records")
    print("-" * 72)
    print(dataframe.head())

    print("\nLast Five Records")
    print("-" * 72)
    print(dataframe.tail())

    print("\nDataFrame Information")
    print("-" * 72)
    dataframe.info()

    print("\nMissing Values")
    print("-" * 72)
    print(dataframe.isna().sum().to_string())

    print("\nDuplicate Records")
    print("-" * 72)
    print(f"Total duplicate rows: {int(dataframe.duplicated().sum())}")

    label_column = find_column(dataframe, "v1")
    message_column = find_column(dataframe, "v2")

    if label_column is not None:
        label_counts = dataframe[label_column].value_counts(dropna=False)

        print("\nLabel Distribution")
        print("-" * 72)
        print(label_counts.to_string())

        print("\nClass Percentages")
        print("-" * 72)
        label_percentages = dataframe[label_column].value_counts(
            normalize=True,
            dropna=False,
        ) * 100
        for label_name, percentage in label_percentages.items():
            print(f"{label_name}: {percentage:.2f}%")

        print("\nUnique Labels")
        print("-" * 72)
        unique_labels = dataframe[label_column].dropna().unique()
        print(list(unique_labels))
    else:
        print("\nLabel Distribution")
        print("-" * 72)
        print("Unexpected column structure: no 'v1' label column was found.")
        print("Available columns: " + ", ".join(map(str, dataframe.columns)))

    if message_column is not None:
        message_series = dataframe[message_column]
        empty_messages = message_series.isna() | message_series.astype(
            "string"
        ).str.strip().eq("")
        message_lengths = message_series.dropna().astype(str).str.len()

        print("\nEmpty Messages")
        print("-" * 72)
        print(f"Total empty or missing messages: {int(empty_messages.sum())}")

        print("\nBasic Message-Length Statistics")
        print("-" * 72)
        if message_lengths.empty:
            print("No message text is available for length analysis.")
        else:
            print(message_lengths.describe().to_string())
    else:
        print("\nEmpty Messages")
        print("-" * 72)
        print("Unexpected column structure: no 'v2' message column was found.")
        print("Available columns: " + ", ".join(map(str, dataframe.columns)))

        print("\nBasic Message-Length Statistics")
        print("-" * 72)
        print("Message-length statistics cannot be calculated without 'v2'.")


def main() -> None:
    """Load and inspect the raw dataset."""
    try:
        dataframe = load_dataset(RAW_DATASET_PATH)
    except (FileNotFoundError, UnicodeDecodeError, pd.errors.ParserError) as error:
        print(f"Error: {error}")
        raise SystemExit(1) from error

    inspect_dataset(dataframe)


if __name__ == "__main__":
    main()
