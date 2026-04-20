import os
import re
import tempfile
import logging
from pathlib import Path
from typing import Optional

import requests
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from fake_news_model import load_detector


detector = None
ocr_engine = None

MIN_NEWS_WORDS = 8
MIN_NEWS_CHARS = 40
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}

GOOGLE_API_KEY = os.getenv("GOOGLE_FACT_CHECK_API_KEY", "")
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
FRONTEND_ORIGINS = [
    "http://localhost:8080",
    "http://127.0.0.1:8080",
]
REQUEST_TIMEOUT_SECONDS = 5

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app():
    flask_app = Flask(__name__)
    flask_app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
    CORS(
        flask_app,
        resources={
            r"/api/*": {
                "origins": FRONTEND_ORIGINS,
            }
        },
    )
    register_routes(flask_app)
    return flask_app


def check_fact_google(query):
    if not GOOGLE_API_KEY:
        return None

    url = f"https://factchecktools.googleapis.com/v1alpha1/claims:search?query={query}&key={GOOGLE_API_KEY}"

    try:
        response = requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
        if response.status_code == 200:
            data = response.json()
            claims = data.get("claims", [])
            if claims:
                claim_review = claims[0].get("claimReview", [])
                if claim_review:
                    textual_rating = claim_review[0].get("textualRating", "").lower()
                    if "false" in textual_rating:
                        return False
                    if "true" in textual_rating:
                        return True
    except Exception as exc:
        logger.warning("Google fact-check lookup failed: %s", exc)

    return None


def check_news_sources(query):
    if not NEWS_API_KEY:
        return 0

    url = (
        "https://newsapi.org/v2/everything"
        f"?q={query}&domains=reuters.com,bbc.co.uk,bbc.com,nytimes.com&apiKey={NEWS_API_KEY}"
    )

    try:
        response = requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
        if response.status_code == 200:
            data = response.json()
            if data.get("status") == "ok":
                return data.get("totalResults", 0)
    except Exception as exc:
        logger.warning("Trusted-source lookup failed: %s", exc)

    return 0


def final_decision(text, model_result):
    fact_check = check_fact_google(text)
    trusted_sources = check_news_sources(text)
    risk_score = float(getattr(model_result, "risk_score", 0.0) or 0.0)
    confidence = float(getattr(model_result, "confidence", 0.0) or 0.0)

    if fact_check is False:
        return "FAKE", model_result.confidence, "Fact-checked as explicitly false by Google Fact Check.", fact_check, trusted_sources

    if fact_check is True:
        return "REAL", model_result.confidence, "Fact-checked as true by Google Fact Check.", fact_check, trusted_sources

    if trusted_sources > 1 and model_result.label != "FAKE":
        return (
            "REAL",
            model_result.confidence,
            f"Found {trusted_sources} trusted sources corroborating this claim.",
            fact_check,
            trusted_sources,
        )

    if model_result.label == "REAL" and (confidence < 88.0 or risk_score >= 0.18):
        return (
            "SUSPICIOUS",
            model_result.confidence,
            "The text appears news-like, but there is not enough independent evidence to safely mark it as real.",
            fact_check,
            trusted_sources,
        )

    if model_result.label == "FAKE" and confidence < 78.0 and risk_score < 0.25:
        return (
            "SUSPICIOUS",
            model_result.confidence,
            "The model leans fake, but the evidence is not strong enough for a confident fake label. Verify before trusting it.",
            fact_check,
            trusted_sources,
        )

    return model_result.label, model_result.confidence, model_result.explanation, fact_check, trusted_sources


def normalize_ocr_text(text):
    return re.sub(r"\s+", " ", text or "").strip()


def get_detector():
    global detector
    if detector is None:
        logger.info("Loading detector from model.pkl")
        detector = load_detector("model.pkl")
    return detector


def get_ocr_engine():
    global ocr_engine
    if ocr_engine is None:
        logger.info("Initializing OCR engine")
        ocr_engine = RapidOCR()
    return ocr_engine


def detector_status():
    try:
        active_detector = get_detector()
        ocr_ready = True
        ocr_error = None
        try:
            get_ocr_engine()
        except Exception as exc:
            ocr_ready = False
            ocr_error = str(exc)

        return {
            "loaded": True,
            "best_model": getattr(active_detector, "best_model_name", None),
            "ensemble_models": getattr(active_detector, "ensemble_model_names", []),
            "ocr_ready": ocr_ready,
            "ocr_error": ocr_error,
        }
    except Exception as exc:
        return {
            "loaded": False,
            "error": str(exc),
            "best_model": None,
            "ensemble_models": [],
            "ocr_ready": False,
            "ocr_error": "OCR not initialized because model loading failed.",
        }


def json_error(message, status_code=500, **extra):
    payload = {"error": message}
    payload.update(extra)
    return jsonify(payload), status_code


def read_text_payload() -> tuple[Optional[str], Optional[tuple]]:
    data = request.get_json(silent=True) or {}
    logger.info("Incoming /api/predict request with %s characters", len((data.get("text") or "").strip()))

    text = (data.get("text") or "").strip()
    if not text:
        return None, json_error("Text is required.", 400)

    return text, None


def looks_like_news_text(text):
    normalized = normalize_ocr_text(text)
    alpha_chars = len(re.findall(r"[A-Za-z]", normalized))
    words = re.findall(r"[A-Za-z]{2,}", normalized)

    if alpha_chars < MIN_NEWS_CHARS:
        return False

    if len(words) < MIN_NEWS_WORDS:
        return False

    return True


def build_prediction_response(text, source, extracted_text=None):
    active_detector = get_detector()
    model_result = active_detector.predict_one(text)

    result, final_confidence, final_explanation, fact_check_result, trusted_count = final_decision(text, model_result)

    return jsonify(
        {
            "prediction": result,
            "confidence": final_confidence,
            "explanation": final_explanation,
            "fact_check_result": fact_check_result,
            "trusted_source_count": trusted_count,
            "source": source,
            "extracted_text": extracted_text,
            "positive_probability": round(model_result.positive_probability * 100.0, 2),
            "margin": round(model_result.margin * 100.0, 2),
            "vote_margin": round(model_result.vote_margin * 100.0, 2),
            "model_votes": model_result.model_votes,
            "best_model": active_detector.best_model_name,
            "ensemble_models": active_detector.ensemble_model_names,
            "suspicious_threshold": round(active_detector.suspicious_threshold * 100.0, 2),
            "risk_score": round(getattr(model_result, "risk_score", 0.0) * 100.0, 2),
            "risk_flags": getattr(model_result, "risk_flags", []) or [],
        }
    )


def build_no_news_response(extracted_text):
    return jsonify(
        {
            "prediction": "NO_NEWS",
            "real": 0.0,
            "fake": 0.0,
            "confidence": 0.0,
            "explanation": "No clear news text was found in this image. Upload an image with readable article text, headline text, or a news screenshot.",
            "source": "image",
            "extracted_text": extracted_text,
        }
    )


def extract_text_from_image(image_path):
    ocr_result, _ = get_ocr_engine()(str(image_path))

    if not ocr_result:
        return ""

    extracted_lines = [item[1] for item in ocr_result if len(item) >= 2 and item[1]]
    return normalize_ocr_text(" ".join(extracted_lines))


def validate_image_file(filename):
    suffix = Path(filename or "").suffix.lower()
    return suffix in ALLOWED_IMAGE_EXTENSIONS


def register_routes(flask_app):
    @flask_app.route("/")
    def index():
        return render_template("index.html")

    @flask_app.route("/api/health")
    def health():
        return jsonify({"status": "ok", "model": detector_status()})

    @flask_app.route("/predict", methods=["POST"])
    @flask_app.route("/api/predict", methods=["POST"])
    def predict():
        try:
            text, error_response = read_text_payload()
            if error_response is not None:
                return error_response

            get_detector()
            return build_prediction_response(text, source="text")
        except FileNotFoundError:
            return json_error("The improved model is not available yet. Run `python train_model.py` first.", 503)
        except Exception as exc:
            logger.exception("Prediction error")
            return json_error("Unable to analyze the content right now.", 500)

    @flask_app.route("/api/predict-image", methods=["POST"])
    def predict_image():
        temp_path = None
        try:
            logger.info("Incoming /api/predict-image request with fields: %s", list(request.files.keys()))

            if "image" not in request.files:
                return json_error("Image file is required.", 400)

            image = request.files["image"]

            if not image.filename:
                return json_error("Please choose an image file.", 400)

            if not validate_image_file(image.filename):
                return json_error("Unsupported image format. Use PNG, JPG, JPEG, BMP, GIF, or WEBP.", 400)

            suffix = Path(image.filename).suffix.lower() or ".png"
            get_detector()

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                image.save(temp_file)
                temp_path = temp_file.name

            with Image.open(temp_path) as opened_image:
                opened_image.verify()

            extracted_text = extract_text_from_image(temp_path)

            if not looks_like_news_text(extracted_text):
                return build_no_news_response(extracted_text)

            return build_prediction_response(extracted_text, source="image", extracted_text=extracted_text)
        except FileNotFoundError:
            return json_error("The improved model is not available yet. Run `python train_model.py` first.", 503)
        except Exception as exc:
            logger.exception("Image prediction error")
            return json_error("Unable to read this image. Please upload a valid news screenshot or article image.", 400)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)


app = create_app()


if __name__ == "__main__":
    app.run(debug=True, port=5000)
