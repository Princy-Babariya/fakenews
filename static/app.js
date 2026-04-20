const newsText = document.getElementById("newsText");
const charCount = document.getElementById("charCount");
const healthStatus = document.getElementById("healthStatus");
const errorBox = document.getElementById("errorBox");
const analyzeTextBtn = document.getElementById("analyzeTextBtn");
const analyzeImageBtn = document.getElementById("analyzeImageBtn");
const clearBtn = document.getElementById("clearBtn");
const imageInput = document.getElementById("imageInput");

const resultPlaceholder = document.getElementById("resultPlaceholder");
const resultContent = document.getElementById("resultContent");
const predictionBadge = document.getElementById("predictionBadge");
const confidenceValue = document.getElementById("confidenceValue");
const explanationValue = document.getElementById("explanationValue");
const trustedSourcesValue = document.getElementById("trustedSourcesValue");
const riskScoreValue = document.getElementById("riskScoreValue");
const detailsList = document.getElementById("detailsList");
const extractedBlock = document.getElementById("extractedBlock");
const extractedTextValue = document.getElementById("extractedTextValue");

const MAX_TEXT_LENGTH = 5000;

function setError(message) {
  errorBox.textContent = message || "";
  errorBox.style.display = message ? "block" : "none";
}

function setLoading(isLoading, type = "text") {
  analyzeTextBtn.disabled = isLoading;
  analyzeImageBtn.disabled = isLoading;
  clearBtn.disabled = isLoading;

  analyzeTextBtn.textContent = isLoading && type === "text" ? "Analyzing..." : "Analyze Text";
  analyzeImageBtn.textContent = isLoading && type === "image" ? "Analyzing..." : "Analyze Image";
}

function updateCharCount() {
  if (newsText.value.length > MAX_TEXT_LENGTH) {
    newsText.value = newsText.value.slice(0, MAX_TEXT_LENGTH);
  }
  charCount.textContent = `${newsText.value.length} / ${MAX_TEXT_LENGTH}`;
}

function badgeClass(label) {
  switch (label) {
    case "REAL":
      return "badge real";
    case "FAKE":
      return "badge fake";
    case "NO_NEWS":
      return "badge no-news";
    default:
      return "badge suspicious";
  }
}

function renderDetails(payload) {
  const items = [
    `Model: ${payload.best_model || "N/A"}`,
    `Ensemble: ${(payload.ensemble_models || []).join(", ") || "N/A"}`,
    `Suspicious Threshold: ${payload.suspicious_threshold ?? 0}%`,
    `Prediction Margin: ${payload.margin ?? 0}%`,
    `Risk Flags: ${(payload.risk_flags || []).join(", ") || "None"}`,
    `Source: ${payload.source || "text"}`,
  ];

  detailsList.innerHTML = "";
  items.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    detailsList.appendChild(li);
  });
}

function renderResult(payload) {
  resultPlaceholder.style.display = "none";
  resultContent.style.display = "block";

  predictionBadge.textContent = payload.prediction || "SUSPICIOUS";
  predictionBadge.className = badgeClass(payload.prediction);
  confidenceValue.textContent = `${Math.round(payload.confidence || 0)}%`;
  explanationValue.textContent = payload.explanation || "No explanation returned.";
  trustedSourcesValue.textContent = `${payload.trusted_source_count ?? 0}`;
  riskScoreValue.textContent = `${Math.round(payload.risk_score || 0)}%`;
  renderDetails(payload);

  if (payload.extracted_text) {
    extractedBlock.style.display = "block";
    extractedTextValue.textContent = payload.extracted_text;
  } else {
    extractedBlock.style.display = "none";
    extractedTextValue.textContent = "";
  }
}

async function parseResponse(response) {
  const contentType = response.headers.get("content-type") || "";
  let payload = {};

  if (contentType.includes("application/json")) {
    payload = await response.json().catch(() => ({}));
  } else {
    const text = await response.text().catch(() => "");
    payload = text ? { error: text } : {};
  }

  if (!response.ok) {
    throw new Error(payload.error || "Unable to analyze the content right now.");
  }

  return payload;
}

async function analyzeText() {
  const text = newsText.value.trim();
  if (!text) {
    setError("Please enter some news text before clicking Analyze Text.");
    return;
  }

  setError("");
  setLoading(true, "text");

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ text }),
    });

    const payload = await parseResponse(response);
    renderResult(payload);
  } catch (error) {
    console.error("Text analysis failed:", error);
    setError(error instanceof Error ? error.message : "Unable to analyze the content right now.");
  } finally {
    setLoading(false);
  }
}

async function analyzeImage() {
  const file = imageInput.files && imageInput.files[0];
  if (!file) {
    setError("Please choose an image before clicking Analyze Image.");
    return;
  }

  setError("");
  setLoading(true, "image");

  try {
    const formData = new FormData();
    formData.append("image", file);

    const response = await fetch("/api/predict-image", {
      method: "POST",
      body: formData,
    });

    const payload = await parseResponse(response);
    renderResult(payload);
  } catch (error) {
    console.error("Image analysis failed:", error);
    setError(error instanceof Error ? error.message : "Unable to analyze the image right now.");
  } finally {
    setLoading(false);
  }
}

async function loadHealth() {
  try {
    const response = await fetch("/api/health");
    const payload = await parseResponse(response);
    const model = payload.model || {};
    const ensembleNames = (model.ensemble_models || []).join(", ") || "Not loaded";

    if (model.loaded) {
      healthStatus.className = "status";
      healthStatus.textContent = `Backend connected. Best model: ${model.best_model}. Ensemble: ${ensembleNames}. OCR ready: ${model.ocr_ready ? "Yes" : "No"}.`;
    } else {
      healthStatus.className = "status warning";
      healthStatus.textContent = model.error || "Backend is running, but the model is not ready.";
    }
  } catch (error) {
    console.error("Health check failed:", error);
    healthStatus.className = "status warning";
    healthStatus.textContent = "Cannot reach the Flask backend. Start app.py and refresh the page.";
  }
}

function clearAll() {
  newsText.value = "";
  imageInput.value = "";
  updateCharCount();
  setError("");
  resultContent.style.display = "none";
  resultPlaceholder.style.display = "block";
  extractedBlock.style.display = "none";
}

newsText.addEventListener("input", updateCharCount);
analyzeTextBtn.addEventListener("click", analyzeText);
analyzeImageBtn.addEventListener("click", analyzeImage);
clearBtn.addEventListener("click", clearAll);

updateCharCount();
loadHealth();
