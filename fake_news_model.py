import pickle
import re
import string
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


RANDOM_STATE = 42
MODEL_PATH = "model.pkl"
LEGACY_VECTORIZER_PATH = "vectorizer.pkl"

IMPORTANT_CONTEXT_WORDS = {
    "no",
    "not",
    "nor",
    "never",
    "none",
    "nobody",
    "nothing",
    "neither",
    "hardly",
    "barely",
    "rarely",
    "without",
    "against",
    "under",
    "over",
    "before",
    "after",
    "during",
    "because",
    "while",
    "until",
}

SENSATIONAL_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"\bshocking\b",
        r"\bunbelievable\b",
        r"\bviral\b",
        r"\bsecret\b",
        r"\bexposed\b",
        r"\bmiracle\b",
        r"\bmust\s+read\b",
        r"\bwhat\s+they\s+don't\s+want\s+you\s+to\s+know\b",
        r"\bguaranteed\b",
        r"\b100%\b",
        r"\bovernight\b",
        r"\bclick\s+here\b",
    ]
]


def make_calibrated_classifier(estimator):
    try:
        return CalibratedClassifierCV(estimator=estimator, cv=3, method="sigmoid")
    except TypeError:
        return CalibratedClassifierCV(base_estimator=estimator, cv=3, method="sigmoid")


def ensure_nltk_resources():
    availability = {}
    for resource_path in ("corpora/stopwords", "corpora/wordnet", "corpora/omw-1.4"):
        try:
            nltk.data.find(resource_path)
            availability[resource_path] = True
        except LookupError:
            availability[resource_path] = False
    return availability


NLTK_RESOURCES = ensure_nltk_resources()


def build_stop_words():
    if NLTK_RESOURCES.get("corpora/stopwords"):
        words = set(stopwords.words("english"))
    else:
        words = set(ENGLISH_STOP_WORDS)
    return words.difference(IMPORTANT_CONTEXT_WORDS)


STOP_WORDS = build_stop_words()
LEMMATIZER = WordNetLemmatizer()
TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:[.,:/-]\d+)*")


def convert_label(value):
    value = str(value).strip().lower()
    if value in {"true", "mostly-true", "half-true"}:
        return 1
    return 0


def normalize_whitespace(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def is_number_token(token):
    return bool(re.fullmatch(r"\d+(?:[.,:/-]\d+)*", token))


def looks_like_proper_noun(token):
    return len(token) > 2 and token[0].isupper() and any(char.islower() for char in token[1:])


def safe_lemmatize(token):
    token = token.lower()

    if NLTK_RESOURCES.get("corpora/wordnet"):
        return LEMMATIZER.lemmatize(token)

    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ves") and len(token) > 4:
        return token[:-3] + "f"
    if token.endswith("ing") and len(token) > 5:
        return token[:-3]
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    if token.endswith("es") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
        return token[:-1]
    return token


def preprocess_text(text):
    text = normalize_whitespace(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("_", " ")

    cleaned_tokens = []
    for token in TOKEN_PATTERN.findall(text):
        if is_number_token(token):
            cleaned_tokens.append("numtoken")
            continue

        lemma = safe_lemmatize(token)
        if looks_like_proper_noun(token):
            cleaned_tokens.append(f"propn_{lemma}")
            continue

        if lemma in STOP_WORDS:
            continue

        cleaned_tokens.append(lemma)

    return " ".join(cleaned_tokens)


def extract_numeric_features(text):
    text = normalize_whitespace(text)
    words = re.findall(r"\b\w+\b", text)
    punctuation_count = sum(1 for char in text if char in string.punctuation)
    capital_words = sum(1 for word in re.findall(r"\b[A-Z]{2,}\b", text))
    proper_nouns = sum(1 for word in re.findall(r"\b[A-Z][a-z]{2,}\b", text))
    numeric_tokens = sum(1 for token in words if any(char.isdigit() for char in token))
    char_len = len(text)
    word_count = len(words)
    avg_word_len = (sum(len(word) for word in words) / word_count) if word_count else 0.0

    return np.array(
        [
            char_len,
            word_count,
            avg_word_len,
            capital_words,
            punctuation_count,
            proper_nouns,
            numeric_tokens,
        ],
        dtype=np.float32,
    )


class TfidfWithStats(BaseEstimator, TransformerMixin):
    def __init__(self, max_features=50000, ngram_range=(1, 3), min_df=2, max_df=0.98):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=True,
            lowercase=False,
            token_pattern=r"(?u)\b\w+\b",
        )

    def fit(self, X, y=None):
        processed = [preprocess_text(text) for text in X]
        self.vectorizer.fit(processed)
        return self

    def transform(self, X):
        processed = [preprocess_text(text) for text in X]
        tfidf_matrix = self.vectorizer.transform(processed)
        numeric_matrix = csr_matrix(np.vstack([extract_numeric_features(text) for text in X]))
        return hstack([tfidf_matrix, numeric_matrix], format="csr")


def make_model_candidates():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            C=4.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "PassiveAggressiveClassifier": make_calibrated_classifier(
            PassiveAggressiveClassifier(
                C=0.5,
                max_iter=3000,
                random_state=RANDOM_STATE,
            )
        ),
        "MultinomialNB": MultinomialNB(alpha=0.35),
        "LinearSVC": make_calibrated_classifier(
            LinearSVC(
                C=1.0,
                class_weight="balanced",
                max_iter=10000,
                random_state=RANDOM_STATE,
            )
        ),
    }


def probability_for_positive(model, X):
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        if probabilities.ndim == 1:
            return probabilities
        return probabilities[:, 1]

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        if np.ndim(scores) > 1:
            scores = scores[:, 0]
        return expit(scores)

    predictions = model.predict(X)
    return np.asarray(predictions, dtype=np.float32)


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def choose_suspicious_threshold(margins, y_true, y_pred):
    margins = np.asarray(margins, dtype=np.float32)
    errors = (np.asarray(y_true) != np.asarray(y_pred)).astype(int)

    if errors.sum() == 0:
        return float(np.quantile(margins, 0.1))

    best_threshold = 0.18
    best_score = -1.0

    for threshold in np.linspace(0.05, 0.45, 17):
        flagged = (margins < threshold).astype(int)
        score = f1_score(errors, flagged, zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold


def choose_positive_decision_threshold(probabilities, y_true, min_precision=0.90):
    probabilities = np.asarray(probabilities, dtype=np.float32)
    y_true = np.asarray(y_true)
    best_threshold = 0.72
    best_recall = -1.0
    fallback_threshold = 0.72
    fallback_f1 = -1.0

    for threshold in np.linspace(0.55, 0.95, 17):
        predicted_positive = probabilities >= threshold
        if predicted_positive.sum() == 0:
            continue

        precision = precision_score(y_true, predicted_positive.astype(int), zero_division=0)
        recall = recall_score(y_true, predicted_positive.astype(int), zero_division=0)
        f1 = f1_score(y_true, predicted_positive.astype(int), zero_division=0)

        if precision >= min_precision and recall > best_recall:
            best_threshold = float(threshold)
            best_recall = float(recall)

        if f1 > fallback_f1:
            fallback_threshold = float(threshold)
            fallback_f1 = float(f1)

    return best_threshold if best_recall >= 0 else fallback_threshold


def choose_negative_decision_threshold(probabilities, y_true, min_precision=0.90):
    probabilities = np.asarray(probabilities, dtype=np.float32)
    y_true = np.asarray(y_true)
    best_threshold = 0.28
    best_recall = -1.0
    fallback_threshold = 0.28
    fallback_f1 = -1.0

    for threshold in np.linspace(0.05, 0.45, 17):
        predicted_negative = probabilities <= threshold
        if predicted_negative.sum() == 0:
            continue

        y_negative = (y_true == 0).astype(int)
        neg_predictions = predicted_negative.astype(int)
        precision = precision_score(y_negative, neg_predictions, zero_division=0)
        recall = recall_score(y_negative, neg_predictions, zero_division=0)
        f1 = f1_score(y_negative, neg_predictions, zero_division=0)

        if precision >= min_precision and recall > best_recall:
            best_threshold = float(threshold)
            best_recall = float(recall)

        if f1 > fallback_f1:
            fallback_threshold = float(threshold)
            fallback_f1 = float(f1)

    return best_threshold if best_recall >= 0 else fallback_threshold


@dataclass
class PredictionResult:
    label: str
    confidence: float
    suspicious: bool
    positive_probability: float
    margin: float
    vote_margin: float
    explanation: str
    model_votes: list
    risk_score: float = 0.0
    risk_flags: list | None = None


def analyze_text_risk(text):
    normalized = normalize_whitespace(text)
    words = re.findall(r"\b\w+\b", normalized)
    uppercase_words = re.findall(r"\b[A-Z]{2,}\b", normalized)
    exclamation_count = normalized.count("!")
    question_count = normalized.count("?")
    url_count = len(re.findall(r"http\S+|www\.\S+", normalized, flags=re.IGNORECASE))

    risk_flags = []
    risk_score = 0.0

    matched_patterns = [pattern.pattern for pattern in SENSATIONAL_PATTERNS if pattern.search(normalized)]
    if matched_patterns:
        risk_flags.append("sensational_phrases")
        risk_score += min(0.35, 0.08 * len(matched_patterns))

    if exclamation_count >= 2 or question_count >= 2:
        risk_flags.append("heavy_punctuation")
        risk_score += 0.18

    if len(uppercase_words) >= 4:
        risk_flags.append("excessive_caps")
        risk_score += 0.16

    if len(words) and len(words) < 25:
        risk_flags.append("short_claim")
        risk_score += 0.1

    if url_count > 0:
        risk_flags.append("embedded_links")
        risk_score += 0.08

    return min(risk_score, 0.95), risk_flags


class LegacyFakeNewsDetector:
    def __init__(self, model, vectorizer):
        self.model = model
        self.vectorizer = vectorizer
        self.best_model_name = type(model).__name__
        self.ensemble_model_names = [self.best_model_name]
        self.suspicious_threshold = 0.18
        self.real_decision_threshold = 0.78

    def _predict_proba(self, text):
        cleaned = preprocess_text(text)
        features = self.vectorizer.transform([cleaned])

        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(features)[0]
            if len(probabilities) > 1:
                return float(probabilities[1])
            return float(probabilities[0])

        if hasattr(self.model, "decision_function"):
            score = self.model.decision_function(features)
            if np.ndim(score) > 0:
                score = score[0]
            return float(expit(score))

        prediction = self.model.predict(features)[0]
        return float(prediction)

    def predict_one(self, text):
        positive_probability = self._predict_proba(text)
        margin = abs(positive_probability - 0.5) * 2.0
        risk_score, risk_flags = analyze_text_risk(text)
        suspicious = margin < self.suspicious_threshold
        should_block_real = positive_probability < self.real_decision_threshold or risk_score >= 0.25

        if suspicious or (positive_probability >= 0.5 and should_block_real):
            label = "SUSPICIOUS"
            explanation = (
                "The text looks partly credible, but the evidence is not strong enough to safely mark it as real. Treat it as suspicious."
            )
        elif positive_probability >= 0.5:
            label = "REAL"
            explanation = "The model found strong evidence of genuine reporting patterns and low-risk language signals."
        else:
            label = "FAKE"
            explanation = "The model found stronger evidence of misleading or sensational language patterns."

        return PredictionResult(
            label=label,
            confidence=round(max(positive_probability, 1.0 - positive_probability) * 100.0, 2),
            suspicious=suspicious,
            positive_probability=positive_probability,
            margin=margin,
            vote_margin=margin,
            explanation=explanation,
            risk_score=risk_score,
            risk_flags=risk_flags,
            model_votes=[
                {
                    "model": self.best_model_name,
                    "label": "REAL" if positive_probability >= 0.5 else "FAKE",
                    "confidence": round(max(positive_probability, 1.0 - positive_probability) * 100.0, 2),
                }
            ],
        )


class FakeNewsDetector:
    def __init__(self, top_k_ensemble=3):
        self.top_k_ensemble = top_k_ensemble
        self.models = {}
        self.best_model_name = None
        self.best_model = None
        self.ensemble_model_names = []
        self.suspicious_threshold = 0.18
        self.real_decision_threshold = 0.72
        self.fake_decision_threshold = 0.32
        self.model_comparison = {}
        self.validation_metrics = {}
        self.test_metrics = {}

    def _build_pipeline(self, estimator):
        return Pipeline(
            steps=[
                ("features", TfidfWithStats(max_features=50000, ngram_range=(1, 3))),
                ("classifier", estimator),
            ]
        )

    def fit(self, X_train, y_train, X_val, y_val):
        comparison = {}

        for name, estimator in make_model_candidates().items():
            pipeline = self._build_pipeline(estimator)
            pipeline.fit(X_train, y_train)
            val_pred = pipeline.predict(X_val)
            metrics = compute_metrics(y_val, val_pred)

            self.models[name] = pipeline
            comparison[name] = metrics

        self.model_comparison = comparison
        ranked_names = sorted(comparison, key=lambda item: comparison[item]["f1"], reverse=True)
        self.best_model_name = ranked_names[0]
        self.best_model = self.models[self.best_model_name]
        self.ensemble_model_names = ranked_names[: min(self.top_k_ensemble, len(ranked_names))]
        self.validation_metrics = {name: comparison[name] for name in ranked_names}

        val_result = self.predict_many(X_val)
        self.suspicious_threshold = choose_suspicious_threshold(val_result["margins"], y_val, val_result["hard_predictions"])
        self.real_decision_threshold = choose_positive_decision_threshold(val_result["positive_probability"], y_val)
        self.fake_decision_threshold = choose_negative_decision_threshold(val_result["positive_probability"], y_val)
        return self

    def evaluate(self, X_test, y_test):
        best_predictions = self.best_model.predict(X_test)
        best_metrics = compute_metrics(y_test, best_predictions)

        ensemble_result = self.predict_many(X_test)
        ensemble_metrics = compute_metrics(y_test, ensemble_result["hard_predictions"])

        self.test_metrics = {
            "best_model": {
                "name": self.best_model_name,
                **best_metrics,
            },
            "ensemble": {
                "models": self.ensemble_model_names,
                "suspicious_threshold": self.suspicious_threshold,
                **ensemble_metrics,
            },
        }
        return self.test_metrics

    def predict_many(self, texts):
        texts = list(texts)
        positive_scores = []
        hard_votes = []

        for name in self.ensemble_model_names:
            model = self.models[name]
            positive_probability = probability_for_positive(model, texts)
            hard_prediction = (positive_probability >= 0.5).astype(int)
            positive_scores.append(positive_probability)
            hard_votes.append(hard_prediction)

        positive_matrix = np.vstack(positive_scores)
        vote_matrix = np.vstack(hard_votes)
        mean_positive = positive_matrix.mean(axis=0)
        vote_ratio = vote_matrix.mean(axis=0)
        hard_predictions = (vote_ratio >= 0.5).astype(int)
        probability_margin = np.abs(mean_positive - 0.5) * 2.0
        vote_margin = np.abs(vote_ratio - 0.5) * 2.0
        combined_margin = (probability_margin + vote_margin) / 2.0

        return {
            "positive_probability": mean_positive,
            "vote_ratio": vote_ratio,
            "hard_predictions": hard_predictions,
            "margins": combined_margin,
            "vote_margin": vote_margin,
        }

    def predict_one(self, text):
        result = self.predict_many([text])
        positive_probability = float(result["positive_probability"][0])
        hard_prediction = int(result["hard_predictions"][0])
        margin = float(result["margins"][0])
        vote_margin = float(result["vote_margin"][0])
        risk_score, risk_flags = analyze_text_risk(text)
        suspicious = margin < self.suspicious_threshold

        model_votes = []
        for name in self.ensemble_model_names:
            model_positive = float(probability_for_positive(self.models[name], [text])[0])
            model_label = "REAL" if model_positive >= 0.5 else "FAKE"
            model_votes.append(
                {
                    "model": name,
                    "label": model_label,
                    "confidence": round(max(model_positive, 1.0 - model_positive) * 100.0, 2),
                }
            )

        strong_real_signal = (
            positive_probability >= self.real_decision_threshold
            and margin >= max(self.suspicious_threshold, 0.30)
            and vote_margin >= 0.50
            and risk_score < 0.25
        )
        strong_fake_signal = positive_probability <= self.fake_decision_threshold and margin >= max(self.suspicious_threshold, 0.25)

        if suspicious:
            label = "SUSPICIOUS"
            explanation = (
                "The top models disagree or their confidence gap is too small, so this text should be treated as suspicious until it is fact-checked."
            )
        elif hard_prediction == 1 and not strong_real_signal:
            label = "SUSPICIOUS"
            explanation = (
                "The text looks partly like standard reporting, but the evidence is not strong enough to safely mark it as real."
            )
        elif hard_prediction == 1 and strong_real_signal:
            label = "REAL"
            explanation = "The ensemble found strong evidence of factual reporting patterns and low-risk language signals."
        elif hard_prediction == 0 and not strong_fake_signal and risk_score < 0.2:
            label = "SUSPICIOUS"
            explanation = "The models lean fake, but not strongly enough to avoid false alarms. Treat this as suspicious and verify it."
        else:
            label = "FAKE"
            explanation = "The ensemble found stronger evidence of misleading or manipulated language patterns than standard reporting."

        return PredictionResult(
            label=label,
            confidence=round(max(positive_probability, 1.0 - positive_probability) * 100.0, 2),
            suspicious=suspicious,
            positive_probability=positive_probability,
            margin=margin,
            vote_margin=vote_margin,
            explanation=explanation,
            risk_score=risk_score,
            risk_flags=risk_flags,
            model_votes=model_votes,
        )

    def save(self, path=MODEL_PATH):
        with open(path, "wb") as model_file:
            pickle.dump(self, model_file)

        legacy_vectorizer = None
        if self.best_model is not None:
            legacy_vectorizer = self.best_model.named_steps["features"].vectorizer

        with open(LEGACY_VECTORIZER_PATH, "wb") as vectorizer_file:
            pickle.dump(legacy_vectorizer, vectorizer_file)

    @classmethod
    def load(cls, path=MODEL_PATH):
        with open(path, "rb") as model_file:
            return pickle.load(model_file)


def load_detector(path=MODEL_PATH):
    resolved_path = Path(path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Model file not found: {resolved_path.resolve()}")
    loaded_object = FakeNewsDetector.load(str(resolved_path))

    if hasattr(loaded_object, "predict_one"):
        return loaded_object

    legacy_vectorizer_path = resolved_path.with_name(LEGACY_VECTORIZER_PATH)
    if not legacy_vectorizer_path.exists():
        raise TypeError(
            "Loaded legacy model format without a compatible vectorizer. Run `python train_model.py` to regenerate the model."
        )

    with open(legacy_vectorizer_path, "rb") as vectorizer_file:
        legacy_vectorizer = pickle.load(vectorizer_file)

    return LegacyFakeNewsDetector(loaded_object, legacy_vectorizer)
