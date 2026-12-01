"""FastAPI web application for MailGuard AI."""

from math import ceil
from pathlib import Path
from typing import Any, Literal

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

from ml.src.train_model import (
    build_model_pipeline,
    load_cleaned_dataset,
    train_and_evaluate,
)
from ml.src.train_email_model import MODEL_PATH as EMAIL_MODEL_PATH


BACKEND_DIRECTORY = Path(__file__).resolve().parents[1]
PROJECT_DIRECTORY = BACKEND_DIRECTORY.parent
DATASET_PATH = (
    BACKEND_DIRECTORY / "ml" / "data" / "processed" / "cleaned_dataset.csv"
)
MODEL_PATH = BACKEND_DIRECTORY / "ml" / "models" / "spam_classifier.joblib"
STATIC_DIRECTORY = PROJECT_DIRECTORY / "frontend"


class PredictionRequest(BaseModel):
    message: str = Field(min_length=1, max_length=15000)
    kind: Literal["sms", "email"] = "sms"


class PredictionResponse(BaseModel):
    label: str
    confidence: float
    spam_probability: float


class ConfusionMatrixRow(BaseModel):
    predicted_ham: int
    predicted_spam: int


class ConfusionMatrixResponse(BaseModel):
    actual_ham: ConfusionMatrixRow
    actual_spam: ConfusionMatrixRow


class ModelStatusResponse(BaseModel):
    status: str
    model: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    training_rows: int
    test_rows: int
    confusion_matrix: ConfusionMatrixResponse


class AppState:
    def __init__(self) -> None:
        self.model: Pipeline | None = None
        self.accuracy: float | None = None
        self.precision: float | None = None
        self.recall: float | None = None
        self.f1_score: float | None = None
        self.training_rows = 0
        self.test_rows = 0
        self.confusion_matrix: dict[str, dict[str, int]] = {}
        self.email_artifact: dict[str, Any] | None = None


state = AppState()
app = FastAPI(title="MailGuard AI", version="1.0.0")


def load_or_train_model() -> None:
    """Load a saved classifier, or train and save it when unavailable."""
    dataframe = load_cleaned_dataset(DATASET_PATH)
    _, accuracy, _, confusion = train_and_evaluate(dataframe)

    true_spam = int(confusion.loc["spam", "spam"])
    predicted_spam = int(confusion.loc[:, "spam"].sum())
    actual_spam = int(confusion.loc["spam", :].sum())
    state.accuracy = accuracy
    state.precision = true_spam / predicted_spam if predicted_spam else 0.0
    state.recall = true_spam / actual_spam if actual_spam else 0.0
    metric_sum = state.precision + state.recall
    state.f1_score = (
        2 * state.precision * state.recall / metric_sum if metric_sum else 0.0
    )
    state.confusion_matrix = {
        "actual_ham": {
            "predicted_ham": int(confusion.loc["ham", "ham"]),
            "predicted_spam": int(confusion.loc["ham", "spam"]),
        },
        "actual_spam": {
            "predicted_ham": int(confusion.loc["spam", "ham"]),
            "predicted_spam": int(confusion.loc["spam", "spam"]),
        },
    }

    if MODEL_PATH.is_file():
        state.model = joblib.load(MODEL_PATH)
    else:
        state.model = build_model_pipeline()
        state.model.fit(
            dataframe["message"].astype(str),
            dataframe["label"].astype(str).str.strip().str.lower(),
        )
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(state.model, MODEL_PATH)

    state.test_rows = ceil(len(dataframe) * 0.2)
    state.training_rows = len(dataframe) - state.test_rows


@app.on_event("startup")
def startup() -> None:
    load_or_train_model()


def ensure_model_ready() -> None:
    if state.model is None:
        load_or_train_model()


def load_email_artifact() -> dict[str, Any]:
    if state.email_artifact is None:
        if not EMAIL_MODEL_PATH.is_file():
            raise HTTPException(
                status_code=503,
                detail=(
                    "The email model has not been trained yet. From the backend "
                    "directory, run: uv run python ml/src/train_email_model.py"
                ),
            )
        artifact = joblib.load(EMAIL_MODEL_PATH)
        if (
            not isinstance(artifact, dict)
            or not isinstance(artifact.get("model"), Pipeline)
            or not isinstance(artifact.get("metrics"), dict)
            or not isinstance(artifact.get("model_name"), str)
        ):
            raise ValueError(f"Invalid email model artifact: {EMAIL_MODEL_PATH}")
        state.email_artifact = artifact
    return state.email_artifact


app.mount("/static", StaticFiles(directory=STATIC_DIRECTORY), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIRECTORY / "index.html")


@app.get("/api/status", response_model=ModelStatusResponse)
def status(kind: Literal["sms", "email"] = "sms") -> ModelStatusResponse:
    if kind == "email":
        artifact = load_email_artifact()
        return ModelStatusResponse(
            status="ready",
            model=artifact["model_name"],
            **artifact["metrics"],
        )

    ensure_model_ready()

    return ModelStatusResponse(
        status="ready",
        model="TF-IDF + Multinomial Naive Bayes",
        accuracy=round(state.accuracy or 0.0, 4),
        precision=round(state.precision or 0.0, 4),
        recall=round(state.recall or 0.0, 4),
        f1_score=round(state.f1_score or 0.0, 4),
        training_rows=state.training_rows,
        test_rows=state.test_rows,
        confusion_matrix=state.confusion_matrix,
    )


@app.post("/api/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be blank.")

    if request.kind == "email":
        model = load_email_artifact()["model"]
    else:
        ensure_model_ready()
        model = state.model
        if model is None:
            raise RuntimeError("The SMS model did not initialize.")
    probabilities = model.predict_proba([message])[0]
    labels = list(model.classes_)
    probability_by_label = dict(zip(labels, probabilities))
    label = str(model.predict([message])[0])
    spam_probability = float(probability_by_label.get("spam", 0.0))
    confidence = float(probability_by_label[label])

    return PredictionResponse(
        label=label,
        confidence=round(confidence, 4),
        spam_probability=round(spam_probability, 4),
    )
