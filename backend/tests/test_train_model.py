"""Focused tests for the baseline model training workflow."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from ml.src.train_model import (
    build_model_pipeline,
    compare_models,
    load_cleaned_dataset,
    split_dataset,
    train_and_evaluate,
)


class TrainModelTests(unittest.TestCase):
    """Check dataset validation, splitting, and baseline evaluation."""

    def setUp(self) -> None:
        self.dataframe = pd.DataFrame(
            {
                "label": ["ham"] * 20 + ["spam"] * 10,
                "message": [
                    f"normal personal message {index}" for index in range(20)
                ]
                + [f"special prize offer {index}" for index in range(10)],
            }
        )

    def test_load_cleaned_dataset_rejects_missing_columns(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            dataset_path = Path(temporary_directory) / "cleaned.csv"
            pd.DataFrame({"category": ["spam"]}).to_csv(dataset_path, index=False)

            with self.assertRaisesRegex(ValueError, "missing required columns"):
                load_cleaned_dataset(dataset_path)

    def test_load_cleaned_dataset_rejects_blank_messages(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            dataset_path = Path(temporary_directory) / "cleaned.csv"
            pd.DataFrame(
                {"label": ["ham", "spam"], "message": [" ", "Prize"]}
            ).to_csv(dataset_path, index=False)

            with self.assertRaisesRegex(ValueError, "blank messages"):
                load_cleaned_dataset(dataset_path)

    def test_split_is_reproducible_and_stratified(self) -> None:
        first_split = split_dataset(self.dataframe)
        second_split = split_dataset(self.dataframe)
        x_train, x_test, y_train, y_test = first_split

        self.assertEqual(len(x_train), 24)
        self.assertEqual(len(x_test), 6)
        self.assertEqual(y_train.value_counts().to_dict(), {"ham": 16, "spam": 8})
        self.assertEqual(y_test.value_counts().to_dict(), {"ham": 4, "spam": 2})
        self.assertTrue(x_train.equals(second_split[0]))
        self.assertTrue(x_test.equals(second_split[1]))
        self.assertTrue(y_train.equals(second_split[2]))
        self.assertTrue(y_test.equals(second_split[3]))

    def test_pipeline_trains_and_returns_test_metrics(self) -> None:
        model, accuracy, report, confusion = train_and_evaluate(self.dataframe)

        self.assertIsInstance(model, type(build_model_pipeline()))
        self.assertGreaterEqual(accuracy, 0.0)
        self.assertLessEqual(accuracy, 1.0)
        self.assertIn("ham", report)
        self.assertIn("spam", report)
        self.assertEqual(confusion.shape, (2, 2))
        self.assertEqual(confusion.to_numpy().sum(), 6)

    def test_compare_models_uses_shared_split_and_reports_spam_metrics(self) -> None:
        comparison = compare_models(self.dataframe)

        self.assertEqual(
            set(comparison),
            {
                "TF-IDF + Multinomial Naive Bayes",
                "TF-IDF + Logistic Regression",
            },
        )
        for metrics in comparison.values():
            self.assertEqual(
                set(metrics),
                {"accuracy", "spam_precision", "spam_recall", "spam_f1"},
            )
            for value in metrics.values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
