"""Tests for the MailGuard AI web API."""

from math import ceil
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app.main import app


class AppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_homepage_is_served(self) -> None:
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("MailGuard AI", response.text)

    def test_status_reports_ready_model(self) -> None:
        response = self.client.get("/api/status")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ready")
        for metric in ("accuracy", "precision", "recall", "f1_score"):
            self.assertGreaterEqual(body[metric], 0.0)
            self.assertLessEqual(body[metric], 1.0)
        self.assertGreater(body["training_rows"], 0)
        self.assertGreater(body["test_rows"], 0)
        total_rows = body["training_rows"] + body["test_rows"]
        self.assertEqual(body["test_rows"], ceil(total_rows * 0.2))
        matrix = body["confusion_matrix"]
        self.assertEqual(
            sum(sum(row.values()) for row in matrix.values()),
            body["test_rows"],
        )

    def test_prediction_returns_label_and_confidence(self) -> None:
        response = self.client.post(
            "/api/predict",
            json={"message": "Congratulations! Claim your free prize now."},
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn(body["label"], {"ham", "spam"})
        self.assertGreaterEqual(body["confidence"], 0.0)
        self.assertLessEqual(body["confidence"], 1.0)

    def test_email_prediction_uses_email_model(self) -> None:
        email_model = Mock()
        email_model.classes_ = ["ham", "spam"]
        email_model.predict.return_value = ["spam"]
        email_model.predict_proba.return_value = [[0.05, 0.95]]

        with patch(
            "app.main.load_email_artifact",
            return_value={"model": email_model},
        ):
            response = self.client.post(
                "/api/predict",
                json={"kind": "email", "message": "A pasted email body"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["label"], "spam")
        email_model.predict.assert_called_once_with(["A pasted email body"])

    def test_blank_prediction_is_rejected(self) -> None:
        response = self.client.post("/api/predict", json={"message": "   "})

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
