"""Clean the raw SMS spam dataset and write a processed CSV.

The raw dataset is read-only. This module keeps the label and message columns,
removes missing or blank messages, normalizes label and message whitespace,
removes duplicate label-message pairs, and writes a clean output file.

Run from the ``ml`` directory:

    uv run python src/clean_dataset.py
"""

from pathlib import Path

import pandas as pd


ML_DIRECTORY = Path(__file__).resolve().parent.parent
RAW_DATASET_PATH = ML_DIRECTORY / "data" / "raw" / "spam_dataset.csv"
PROCESSED_DATASET_PATH = (
    ML_DIRECTORY / "data" / "processed" / "cleaned_dataset.csv"
)


def find_column(dataframe: pd.DataFrame, expected_name: str) -> str:
    """Find a required column by exact or case-insensitive name."""
    if expected_name in dataframe.columns:
        return expected_name

    normalized_name = expected_name.strip().lower()
    for column_name in dataframe.columns:
        if str(column_name).strip().lower() == normalized_name:
            return str(column_name)

    raise KeyError(
        f"Required column '{expected_name}' was not found. "
        f"Available columns: {', '.join(map(str, dataframe.columns))}"
    )


def load_raw_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load the raw CSV using the dataset's known Latin-1 encoding."""
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found: {dataset_path}. "
            "Place spam_dataset.csv in ml/data/raw/."
        )

    return pd.read_csv(dataset_path, encoding="latin-1")


def clean_dataframe(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Create a cleaned copy without modifying the source DataFrame."""
    original_row_count = len(dataframe)
    label_column = find_column(dataframe, "v1")
    message_column = find_column(dataframe, "v2")

    cleaned_dataframe = dataframe[[label_column, message_column]].copy()
    cleaned_dataframe = cleaned_dataframe.rename(
        columns={label_column: "label", message_column: "message"}
    )

    cleaned_dataframe["label"] = (
        cleaned_dataframe["label"].astype("string").str.strip().str.lower()
    )
    cleaned_dataframe["message"] = (
        cleaned_dataframe["message"].astype("string").str.strip()
    )

    invalid_label_mask = cleaned_dataframe["label"].isna()
    invalid_message_mask = (
        cleaned_dataframe["message"].isna()
        | cleaned_dataframe["message"].str.strip().eq("")
    )
    unexpected_label_mask = (
        ~cleaned_dataframe["label"].isna()
        & ~cleaned_dataframe["label"].isin(["ham", "spam"])
    )

    removed_invalid_label_rows = int(invalid_label_mask.sum())
    removed_invalid_message_rows = int(invalid_message_mask.sum())
    removed_unexpected_label_rows = int(unexpected_label_mask.sum())

    valid_rows_mask = (
        ~invalid_label_mask
        & ~invalid_message_mask
        & ~unexpected_label_mask
    )
    cleaned_dataframe = cleaned_dataframe.loc[valid_rows_mask].copy()

    duplicate_row_count = int(
        cleaned_dataframe.duplicated(subset=["label", "message"]).sum()
    )
    cleaned_dataframe = cleaned_dataframe.drop_duplicates(
        subset=["label", "message"],
        keep="first",
    )
    cleaned_dataframe = cleaned_dataframe.reset_index(drop=True)

    report = {
        "original_rows": original_row_count,
        "removed_invalid_labels": removed_invalid_label_rows,
        "removed_invalid_messages": removed_invalid_message_rows,
        "removed_unexpected_labels": removed_unexpected_label_rows,
        "removed_duplicates": duplicate_row_count,
        "cleaned_rows": len(cleaned_dataframe),
    }
    return cleaned_dataframe, report


def print_cleaning_report(report: dict[str, int]) -> None:
    """Print the cleaning summary."""
    print("\n" + "=" * 72)
    print("MAILGUARD AI - DATASET CLEANING")
    print("=" * 72)

    for name, value in report.items():
        label = name.replace("_", " ").capitalize()
        print(f"{label}: {value}")


def save_cleaned_dataset(
    cleaned_dataframe: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save the cleaned DataFrame and create the output directory if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_dataframe.to_csv(output_path, index=False, encoding="utf-8")


def main() -> None:
    """Load, clean, report, and save the SMS spam dataset."""
    try:
        raw_dataframe = load_raw_dataset(RAW_DATASET_PATH)
        cleaned_dataframe, report = clean_dataframe(raw_dataframe)
        print_cleaning_report(report)
        save_cleaned_dataset(cleaned_dataframe, PROCESSED_DATASET_PATH)
        print(f"\nCleaned dataset written to: {PROCESSED_DATASET_PATH}")
    except (FileNotFoundError, KeyError, pd.errors.ParserError) as error:
        print(f"Error: {error}")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
