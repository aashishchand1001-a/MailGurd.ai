const form = document.querySelector("#prediction-form");
const messageInput = document.querySelector("#message");
const messageKind = document.querySelector("#message-kind");
const messageLabel = document.querySelector("#message-label");
const checkerTitle = document.querySelector("#checker-title");
const characterCount = document.querySelector("#character-count");
const submitButton = document.querySelector("#submit-button");
const result = document.querySelector("#result");
const resultValue = document.querySelector("#result-value");
const confidenceValue = document.querySelector("#confidence-value");
const probabilityBar = document.querySelector("#probability-bar");
const resultNote = document.querySelector("#result-note");
const errorElement = document.querySelector("#error");
const statusElement = document.querySelector("#status");
const clearButton = document.querySelector("#clear-button");
const exampleButtons = document.querySelectorAll(".example");
const examplesContainer = document.querySelector(".examples");
const modelName = document.querySelector("#model-name");
const trainingRows = document.querySelector("#training-rows");
const testRows = document.querySelector("#test-rows");
const precisionScore = document.querySelector("#precision-score");
const recallScore = document.querySelector("#recall-score");
const f1Score = document.querySelector("#f1-score");
const matrixHamHam = document.querySelector("#matrix-ham-ham");
const matrixHamSpam = document.querySelector("#matrix-ham-spam");
const matrixSpamHam = document.querySelector("#matrix-spam-ham");
const matrixSpamSpam = document.querySelector("#matrix-spam-spam");
const maxMessageLength = 15000;

async function loadStatus() {
  try {
    const response = await fetch(
      `/api/status?kind=${encodeURIComponent(messageKind.value)}`,
    );
    if (!response.ok) {
      const body = await response.json();
      throw new Error(body.detail || "The model is not ready.");
    }
    const modelStatus = await response.json();
    statusElement.textContent = `${Math.round(modelStatus.accuracy * 100)}% accuracy`;
    statusElement.className = "status ready";
    modelName.textContent = modelStatus.model;
    trainingRows.textContent = modelStatus.training_rows.toLocaleString();
    testRows.textContent = modelStatus.test_rows.toLocaleString();
    precisionScore.textContent = `${Math.round(modelStatus.precision * 100)}%`;
    recallScore.textContent = `${Math.round(modelStatus.recall * 100)}%`;
    f1Score.textContent = `${Math.round(modelStatus.f1_score * 100)}%`;
    const matrix = modelStatus.confusion_matrix;
    matrixHamHam.textContent = matrix.actual_ham.predicted_ham;
    matrixHamSpam.textContent = matrix.actual_ham.predicted_spam;
    matrixSpamHam.textContent = matrix.actual_spam.predicted_ham;
    matrixSpamSpam.textContent = matrix.actual_spam.predicted_spam;
    errorElement.hidden = true;
  } catch (error) {
    statusElement.textContent = "Model unavailable";
    statusElement.className = "status unavailable";
    modelName.textContent = "Unavailable";
    errorElement.textContent = error.message;
    errorElement.hidden = false;
  }
}

function updateCharacterCount() {
  characterCount.textContent =
    `${messageInput.value.length} / ${maxMessageLength}`;
  characterCount.classList.toggle(
    "near-limit",
    messageInput.value.length >= maxMessageLength * 0.9,
  );
}

function updateMessageKind() {
  const isEmail = messageKind.value === "email";
  checkerTitle.textContent = isEmail ? "Analyze email" : "Analyze SMS";
  messageLabel.textContent = isEmail ? "Email text" : "SMS text";
  messageInput.placeholder = isEmail
    ? "Paste an email subject and body here..."
    : "Paste a text message here...";
  submitButton.textContent = isEmail ? "Check email" : "Check SMS";
  examplesContainer.setAttribute(
    "aria-label",
    isEmail ? "Example emails" : "Example SMS messages",
  );
  loadStatus();
}

messageInput.addEventListener("input", () => {
  updateCharacterCount();
  if (!errorElement.hidden) errorElement.hidden = true;
});

messageKind.addEventListener("change", () => {
  result.hidden = true;
  errorElement.hidden = true;
  updateMessageKind();
});

clearButton.addEventListener("click", () => {
  messageInput.value = "";
  result.hidden = true;
  errorElement.hidden = true;
  updateCharacterCount();
  messageInput.focus();
});

exampleButtons.forEach((button) => {
  button.addEventListener("click", () => {
    messageInput.value =
      button.dataset[`${messageKind.value}Message`];
    updateCharacterCount();
    messageInput.focus();
  });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const message = messageInput.value.trim();
  if (!message) {
    errorElement.textContent = "Enter a message to analyze.";
    errorElement.hidden = false;
    return;
  }

  errorElement.hidden = true;
  result.hidden = true;
  submitButton.disabled = true;
  submitButton.textContent = "Analyzing...";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, kind: messageKind.value }),
    });

    if (!response.ok) {
      const body = await response.json();
      throw new Error(body.detail || "Prediction failed.");
    }

    const prediction = await response.json();
    result.className = `result ${prediction.label}`;
    resultValue.textContent = prediction.label === "spam" ? "Spam" : "Not spam";
    confidenceValue.textContent = `${Math.round(prediction.confidence * 100)}%`;
    probabilityBar.style.width = `${Math.round(prediction.spam_probability * 100)}%`;
    resultNote.textContent =
      prediction.label === "spam"
        ? "Be cautious and verify links or requests before acting."
        : "This looks more like a normal message, but always verify suspicious requests.";
    result.hidden = false;
  } catch (error) {
    errorElement.textContent = error.message;
    errorElement.hidden = false;
  } finally {
    submitButton.disabled = false;
    submitButton.textContent =
      messageKind.value === "email" ? "Check email" : "Check SMS";
  }
});

updateMessageKind();
