"""Train an email spam classifier from the SpamAssassin public corpus.

Run from the ``backend`` directory:

    uv run python ml/src/train_email_model.py

The script downloads the public corpus to a temporary directory, uses it for
training, and saves only the fitted classifier and evaluation metrics.
"""

from email import policy
from email.message import Message
from email.parser import BytesParser
from html.parser import HTMLParser
from math import ceil
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from typing import Any
from urllib.request import urlopen

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


ML_DIRECTORY = Path(__file__).resolve().parent.parent
MODEL_PATH = ML_DIRECTORY / "models" / "email_spam_classifier.joblib"
CORPUS_URLS = {
    "ham": (
        "https://spamassassin.apache.org/old/publiccorpus/"
        "20030228_easy_ham.tar.bz2"
    ),
    "spam": (
        "https://spamassassin.apache.org/old/publiccorpus/"
        "20030228_spam.tar.bz2"
    ),
}
TEST_SIZE = 0.2
RANDOM_STATE = 42


class HTMLTextExtractor(HTMLParser):
    """Extract readable text from HTML-only email parts."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.ignored_depth = 0

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        if tag in {"script", "style"}:
            self.ignored_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self.ignored_depth:
            self.ignored_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self.ignored_depth:
            text = data.strip()
            if text:
                self.parts.append(text)


def _decode_text_part(part: Message) -> str:
    payload = part.get_payload(decode=True)
    if payload is None:
        raw_payload = part.get_payload()
        return raw_payload if isinstance(raw_payload, str) else ""

    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def email_to_text(raw_email: bytes) -> str:
    """Return a plain-text representation of an email's subject and body."""
    email_message = BytesParser(policy=policy.default).parsebytes(raw_email)
    sections: list[str] = []
    subject = str(email_message.get("subject", "")).strip()
    if subject:
        sections.append(f"Subject: {subject}")

    plain_parts: list[str] = []
    html_parts: list[str] = []
    for part in email_message.walk():
        if part.get_content_disposition() == "attachment":
            continue
        content_type = part.get_content_type()
        if content_type == "text/plain":
            plain_parts.append(_decode_text_part(part))
        elif content_type == "text/html":
            html_parts.append(_decode_text_part(part))

    body_parts = plain_parts
    if not body_parts and html_parts:
        for html in html_parts:
            parser = HTMLTextExtractor()
            parser.feed(html)
            body_parts.append(" ".join(parser.parts))

    body = "\n".join(part.strip() for part in body_parts if part.strip())
    if body:
        sections.append(body)
    return "\n".join(sections).strip()


def _load_archive(archive_path: Path, label: str) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with tarfile.open(archive_path, mode="r:bz2") as archive:
        for member in archive:
            if not member.isfile():
                continue
            email_file = archive.extractfile(member)
            if email_file is None:
                continue
            message = email_to_text(email_file.read())
            if message:
                records.append({"label": label, "message": message})
    return records


def load_email_corpus(
    ham_archive_path: Path | None = None,
    spam_archive_path: Path | None = None,
) -> pd.DataFrame:
    """Load labeled messages from local archives or the public corpus."""
    if (ham_archive_path is None) != (spam_archive_path is None):
        raise ValueError("Provide both corpus archive paths, or neither.")

    if ham_archive_path is not None and spam_archive_path is not None:
        records = _load_archive(ham_archive_path, "ham")
        records.extend(_load_archive(spam_archive_path, "spam"))
    else:
        with TemporaryDirectory(prefix="mailguard-email-corpus-") as temp_dir:
            temp_path = Path(temp_dir)
            archive_paths: dict[str, Path] = {}
            for label, url in CORPUS_URLS.items():
                archive_path = temp_path / f"{label}.tar.bz2"
                with urlopen(url, timeout=60) as response:
                    archive_path.write_bytes(response.read())
                archive_paths[label] = archive_path

            records = _load_archive(archive_paths["ham"], "ham")
            records.extend(_load_archive(archive_paths["spam"], "spam"))

    dataframe = pd.DataFrame.from_records(records, columns=["label", "message"])
    if dataframe.empty or set(dataframe["label"]) != {"ham", "spam"}:
        raise ValueError("The email corpus must contain both ham and spam messages.")
    return dataframe.drop_duplicates(subset=["label", "message"]).reset_index(drop=True)


def build_email_model() -> Pipeline:
    """Build the email text classification pipeline."""
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def train_email_model(
    dataframe: pd.DataFrame,
    model_path: Path = MODEL_PATH,
) -> dict[str, Any]:
    """Train, evaluate, and persist the email classifier and its metrics."""
    features = dataframe["message"].astype(str)
    labels = dataframe["label"].astype(str).str.strip().str.lower()
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    model = build_email_model()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    report = classification_report(
        y_test,
        predictions,
        labels=["ham", "spam"],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=["ham", "spam"])
    test_rows = ceil(len(dataframe) * TEST_SIZE)
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(report["spam"]["precision"]),
        "recall": float(report["spam"]["recall"]),
        "f1_score": float(report["spam"]["f1-score"]),
        "training_rows": len(dataframe) - test_rows,
        "test_rows": test_rows,
        "confusion_matrix": {
            "actual_ham": {
                "predicted_ham": int(matrix[0, 0]),
                "predicted_spam": int(matrix[0, 1]),
            },
            "actual_spam": {
                "predicted_ham": int(matrix[1, 0]),
                "predicted_spam": int(matrix[1, 1]),
            },
        },
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "model_name": "TF-IDF + class-balanced Logistic Regression",
            "metrics": metrics,
        },
        model_path,
    )
    return metrics


def main() -> None:
    """Download, train, report, and save the email spam classifier."""
    dataframe = load_email_corpus()
    metrics = train_email_model(dataframe)
    print("Email model evaluation (held-out test split)")
    print(f"Training messages: {metrics['training_rows']}")
    print(f"Test messages: {metrics['test_rows']}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Spam precision: {metrics['precision']:.4f}")
    print(f"Spam recall: {metrics['recall']:.4f}")
    print(f"Spam F1: {metrics['f1_score']:.4f}")
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(metrics["confusion_matrix"])
    print(f"Saved email model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
