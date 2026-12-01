"""Train and evaluate a baseline SMS spam classifier.

Run from the ``ml`` directory:

    uv run python src/train_model.py
"""

from math import ceil
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


ML_DIRECTORY = Path(__file__).resolve().parent.parent
DATASET_PATH = ML_DIRECTORY / "data" / "processed" / "cleaned_dataset.csv"
EXPECTED_LABELS = ("ham", "spam")
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_cleaned_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load and validate the cleaned CSV needed for model training."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {dataset_path}")

    dataframe = pd.read_csv(dataset_path)
    required_columns = {"label", "message"}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        missing_names = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing_names}")

    if dataframe.empty:
        raise ValueError("The cleaned dataset contains no records.")

    if dataframe[["label", "message"]].isna().any().any():
        raise ValueError("The cleaned dataset contains missing labels or messages.")

    if dataframe["message"].astype("string").str.strip().eq("").any():
        raise ValueError("The cleaned dataset contains blank messages.")

    actual_labels = set(dataframe["label"].astype(str).str.strip().str.lower())
    if actual_labels != set(EXPECTED_LABELS):
        raise ValueError(
            "Expected both ham and spam labels only; "
            f"found: {', '.join(sorted(actual_labels)) or '(none)'}"
        )

    return dataframe


def split_dataset(
    dataframe: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Create a reproducible train/test split that preserves class proportions."""
    features = dataframe["message"].astype(str)
    labels = dataframe["label"].astype(str).str.strip().str.lower()

    return train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )


def build_model_pipeline() -> Pipeline:
    """Build TF-IDF and Naive Bayes as one leakage-safe estimator."""
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer()),
            ("classifier", MultinomialNB()),
        ]
    )


def compare_models(dataframe: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compare two classifiers on the same stratified held-out split."""
    x_train, x_test, y_train, y_test = split_dataset(dataframe)
    candidates = {
        "TF-IDF + Multinomial Naive Bayes": build_model_pipeline(),
        "TF-IDF + Logistic Regression": Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer()),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
    }
    comparison: dict[str, dict[str, float]] = {}

    for name, model in candidates.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        report = classification_report(
            y_test,
            predictions,
            labels=list(EXPECTED_LABELS),
            output_dict=True,
            zero_division=0,
        )
        comparison[name] = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "spam_precision": float(report["spam"]["precision"]),
            "spam_recall": float(report["spam"]["recall"]),
            "spam_f1": float(report["spam"]["f1-score"]),
        }

    return comparison


def train_and_evaluate(
    dataframe: pd.DataFrame,
) -> tuple[Pipeline, float, str, pd.DataFrame]:
    """Fit on training data and return metrics computed on the held-out test set."""
    x_train, x_test, y_train, y_test = split_dataset(dataframe)
    model = build_model_pipeline()
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test,
        predictions,
        labels=list(EXPECTED_LABELS),
        target_names=list(EXPECTED_LABELS),
        zero_division=0,
    )
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=list(EXPECTED_LABELS),
    )
    confusion = pd.DataFrame(
        matrix,
        index=pd.Index(EXPECTED_LABELS, name="actual"),
        columns=pd.Index(EXPECTED_LABELS, name="predicted"),
    )
    return model, accuracy, report, confusion


def print_evaluation_report(
    accuracy: float,
    classification_metrics: str,
    confusion: pd.DataFrame,
    training_rows: int,
    test_rows: int,
) -> None:
    """Display the baseline model evaluation in the terminal."""
    print("\n" + "=" * 72)
    print("MAILGUARD AI - BASELINE MODEL EVALUATION")
    print("=" * 72)
    print("Model: TF-IDF + Multinomial Naive Bayes")
    print(f"Training rows: {training_rows}")
    print(f"Test rows: {test_rows}")
    print(f"Accuracy: {accuracy:.4f}")

    print("\nClassification Report")
    print("-" * 72)
    print(classification_metrics)

    print("Confusion Matrix (rows = actual, columns = predicted)")
    print("-" * 72)
    print(confusion.to_string())


def print_model_comparison(comparison: dict[str, dict[str, float]]) -> None:
    """Print held-out scores for each model using the same data split."""
    print("\nModel Comparison (same held-out test split)")
    print("-" * 72)
    print(f"{'Model':39} {'Accuracy':>9} {'Spam P':>9} {'Spam R':>9} {'Spam F1':>9}")
    for name, metrics in comparison.items():
        print(
            f"{name:39} "
            f"{metrics['accuracy']:9.4f} "
            f"{metrics['spam_precision']:9.4f} "
            f"{metrics['spam_recall']:9.4f} "
            f"{metrics['spam_f1']:9.4f}"
        )


def main() -> None:
    """Load the cleaned dataset, train the baseline, and print test metrics."""
    try:
        dataframe = load_cleaned_dataset(DATASET_PATH)
        _, accuracy, report, confusion = train_and_evaluate(dataframe)
        comparison = compare_models(dataframe)
    except (
        FileNotFoundError,
        pd.errors.ParserError,
        ValueError,
    ) as error:
        print(f"Error: {error}")
        raise SystemExit(1) from error

    test_rows = ceil(len(dataframe) * TEST_SIZE)
    print_evaluation_report(
        accuracy=accuracy,
        classification_metrics=report,
        confusion=confusion,
        training_rows=len(dataframe) - test_rows,
        test_rows=test_rows,
    )
    print_model_comparison(comparison)


if __name__ == "__main__":
    main()
