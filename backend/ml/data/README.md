# ML Dataset

- `raw/spam_dataset.csv`: Original SMS spam dataset.
- `processed/cleaned_dataset.csv`: Reserved for the cleaned and preprocessed dataset.

Run the following commands from the `backend` directory.

## Inspection

`uv run python ml/src/inspect_dataset.py` inspects the raw dataset without
modifying it.

## Cleaning

`uv run python ml/src/clean_dataset.py`:

- Keep only the `v1` label and `v2` message columns.
- Trim surrounding whitespace.
- Remove missing, blank, and unexpected-label rows.
- Remove duplicate label/message pairs.
- Write the result to `processed/cleaned_dataset.csv`.

## Baseline Model

`uv run python ml/src/train_model.py` trains and evaluates a TF-IDF and
Multinomial Naive Bayes baseline on a stratified train/test split. Evaluation
metrics are printed to the terminal; the test set is held out from TF-IDF
fitting. This step does not save a model file.

## Web Application

Run `uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000` from
the `backend` directory, then open `http://127.0.0.1:8000`.

The web app has separate SMS and email modes. Train the email model first by
running `uv run python ml/src/train_email_model.py` from `backend`. The script
temporarily downloads the SpamAssassin public corpus, then saves only the
trained model and held-out evaluation metrics under `ml/models/`.
