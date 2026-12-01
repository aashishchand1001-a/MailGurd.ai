"""Tests for parsing and training the email spam classifier."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile
import unittest

import joblib
import pandas as pd

from ml.src.train_email_model import email_to_text, load_email_corpus, train_email_model


class EmailModelTests(unittest.TestCase):
    def test_email_to_text_extracts_subject_and_plain_body(self) -> None:
        message = (
            b"Subject: Weekly offer\r\n"
            b"Content-Type: text/plain; charset=utf-8\r\n\r\n"
            b"Claim your prize today."
        )

        self.assertEqual(
            email_to_text(message),
            "Subject: Weekly offer\nClaim your prize today.",
        )

    def test_email_to_text_falls_back_to_html_body(self) -> None:
        message = (
            b"Content-Type: text/html; charset=utf-8\r\n\r\n"
            b"<html><style>hidden</style><body>Visible <b>offer</b></body></html>"
        )

        self.assertEqual(email_to_text(message), "Visible offer")

    def test_load_corpus_reads_ham_and_spam_archives(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            ham_path = Path(temporary_directory) / "ham.tar.bz2"
            spam_path = Path(temporary_directory) / "spam.tar.bz2"
            self._write_archive(ham_path, "normal conversation")
            self._write_archive(spam_path, "claim your prize")

            dataframe = load_email_corpus(ham_path, spam_path)

        self.assertEqual(dataframe["label"].value_counts().to_dict(), {
            "ham": 1,
            "spam": 1,
        })
        self.assertIn("normal conversation", dataframe.loc[0, "message"])

    def test_training_saves_model_and_test_metrics(self) -> None:
        dataframe = pd.DataFrame(
            {
                "label": ["ham"] * 20 + ["spam"] * 20,
                "message": [
                    f"project meeting notes schedule {index}" for index in range(20)
                ]
                + [
                    f"claim free prize money offer {index}" for index in range(20)
                ],
            }
        )
        with TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "email-model.joblib"

            metrics = train_email_model(dataframe, model_path)

            self.assertTrue(model_path.is_file())
            self.assertEqual(metrics["training_rows"] + metrics["test_rows"], 40)
            self.assertEqual(
                sum(
                    sum(row.values())
                    for row in metrics["confusion_matrix"].values()
                ),
                8,
            )
            model = joblib.load(model_path)["model"]
            prediction = model.predict(
                ["Selected to earn money: claim your free prize offer today."]
            )[0]
            self.assertEqual(prediction, "spam")
            for name in ("accuracy", "precision", "recall", "f1_score"):
                self.assertGreaterEqual(metrics[name], 0.0)
                self.assertLessEqual(metrics[name], 1.0)

    @staticmethod
    def _write_archive(path: Path, body: str) -> None:
        message = f"Subject: test\r\nContent-Type: text/plain\r\n\r\n{body}".encode()
        info = tarfile.TarInfo("messages/00001")
        info.size = len(message)
        with tarfile.open(path, mode="w:bz2") as archive:
            archive.addfile(info, BytesIO(message))


if __name__ == "__main__":
    unittest.main()
