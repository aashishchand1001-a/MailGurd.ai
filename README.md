# MailGuard AI

MailGuard AI is a beginner-friendly email and SMS spam detection project built
with Python, scikit-learn, FastAPI, HTML, CSS, and JavaScript. It demonstrates
a complete machine-learning workflow: data preparation, model training,
evaluation, API integration, and a browser interface.

The app supports pasted email text and SMS messages with separate classifiers.
The SMS model uses TF-IDF and Multinomial Naive Bayes. The email model uses
TF-IDF and class-balanced Logistic Regression, trained on the SpamAssassin
public email corpus. Both use a held-out test split. This is a student demo,
not a production spam filter.

## Project structure

```text
mailguard-ai/
├── backend/
│   ├── app/                 # FastAPI application
│   ├── ml/
│   │   ├── data/            # Raw and processed datasets
│   │   ├── models/          # Saved classifier
│   │   └── src/             # Dataset and model scripts
│   ├── tests/               # Backend and ML tests
│   ├── pyproject.toml
│   └── uv.lock
└── frontend/
    ├── index.html
    ├── app.js
    └── styles.css
```

## Run locally

From a terminal, install dependencies and start the backend:

```bash
cd backend
uv sync
uv run python ml/src/train_email_model.py
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in a browser. The FastAPI
backend serves the frontend at `/` and provides `/api/status` and
`/api/predict`.

## Tests

From the `backend` directory:

```bash
uv run python -m unittest discover -s tests -v
```

## Train the email model

From the `backend` directory, run:

```bash
uv run python ml/src/train_email_model.py
```

The script downloads the SpamAssassin `easy_ham` and `spam` archives to a
temporary directory, evaluates the model, and saves the model artifact under
`backend/ml/models/`. It does not keep the original email messages. Train this
model before using Email mode. If it is missing, the API returns instructions
to train it.

The corpus is provided for spam-filter development. Email text remains
copyrighted by its original senders, and the corpus documentation warns
against sending the sample messages to live email systems. Do not redistribute
the corpus or use its messages for live testing.

## What you can change or improve

- Add more representative examples and tests for edge cases.
- Try n-grams, cross-validation, or hyperparameter tuning and compare results.
- Add privacy-conscious detection history or batch CSV analysis.
- Expand the confusion-matrix explanation with examples of false positives and
  missed spam.
- Consider a component framework only if it supports your learning goals.

## Student project notes

- Keep the raw dataset unchanged and run the cleaning script before training.
- Record the test accuracy and compare it before and after model changes.
- Do not treat a single accuracy score as proof that a spam filter is safe.
- Avoid collecting or storing real personal messages for this demo.

## Dataset citation

The SMS model uses the
[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
Dataset citation: Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection*
[Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84.
The dataset is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Related paper: Almeida, T. A., Hidalgo, J. M., & Yamakami, A. (2011).
“Contributions to the study of SMS spam filtering: New collection and results.”
*Proceedings of the 2011 ACM Symposium on Document Engineering*.
https://doi.org/10.1145/2034691.2034742

The email classifier uses the [SpamAssassin Public Mail Corpus](https://spamassassin.apache.org/old/publiccorpus/).
Corpus documentation: https://spamassassin.apache.org/old/publiccorpus/readme.html

## Dataset and model commands

Run these from the `backend` directory:

```bash
uv run python ml/src/inspect_dataset.py
uv run python ml/src/clean_dataset.py
uv run python ml/src/train_model.py
```
