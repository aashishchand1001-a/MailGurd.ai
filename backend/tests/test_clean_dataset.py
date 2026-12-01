"""Focused tests for dataset cleaning behavior."""

import unittest

import pandas as pd

from ml.src.clean_dataset import clean_dataframe


class CleanDatasetTests(unittest.TestCase):
    """Verify that cleaning removes only the intended data."""

    def test_clean_dataframe_selects_valid_unique_records(self) -> None:
        dataframe = pd.DataFrame(
            {
                "v1": ["ham", " spam ", "ham", "other", None],
                "v2": [" Hello ", "Offer now", "Hello", "Valid text", ""],
                "Unnamed: 2": [None, None, None, None, None],
            }
        )

        cleaned, report = clean_dataframe(dataframe)

        self.assertEqual(
            cleaned.to_dict("records"),
            [
                {"label": "ham", "message": "Hello"},
                {"label": "spam", "message": "Offer now"},
            ],
        )
        self.assertEqual(report["original_rows"], 5)
        self.assertEqual(report["removed_duplicates"], 1)
        self.assertEqual(report["removed_unexpected_labels"], 1)
        self.assertEqual(report["removed_invalid_messages"], 1)
        self.assertEqual(report["cleaned_rows"], 2)

    def test_clean_dataframe_requires_expected_columns(self) -> None:
        dataframe = pd.DataFrame({"category": ["spam"], "text": ["Offer"]})

        with self.assertRaises(KeyError):
            clean_dataframe(dataframe)


if __name__ == "__main__":
    unittest.main()
