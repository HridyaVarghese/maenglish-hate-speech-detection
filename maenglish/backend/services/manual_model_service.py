import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from maenglish.backend.preprocessing.text_cleaner import clean_text
from maenglish.backend.schemas import ManualAnalysisResponse
from maenglish.backend.services.offensive_policy import has_direct_insult


PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASELINE_ROOT = PROJECT_ROOT / "saved_models" / "baselines"
OFFENSIVE_THRESHOLD = 0.55
LANGUAGE_CONFIDENCE_THRESHOLD = 0.56
_models_initialized = False
MALAYALAM_LATIN_MARKERS = {
    "alla",
    "alle",
    "eda",
    "edi",
    "enikku",
    "entha",
    "njan",
    "ni",
    "nee",
    "ningal",
    "ninakku",
    "poda",
    "podaa",
    "pooda",
    "poyi",
    "poyikko",
    "sheri",
    "sheriyalla",
}
ENGLISH_GREETING_PATTERN = re.compile(
    r"(?:hello+|helo+|hi+|hey+|howdy|greetings)"
)

_language_model: Any | None = None
_offensive_model: Any | None = None
_hate_model: Any | None = None
_language_metrics: dict[str, Any] | None = None
_offensive_metrics: dict[str, Any] | None = None
_hate_metrics: dict[str, Any] | None = None


def _load_models() -> bool:
    global _language_model, _offensive_model
    global _language_metrics, _offensive_metrics
    global _hate_model, _hate_metrics, _models_initialized

    if _models_initialized:
        return True

    language_path = BASELINE_ROOT / "language" / "model.joblib"
    offensive_path = BASELINE_ROOT / "offensive" / "model.joblib"
    if not language_path.exists() or not offensive_path.exists():
        return False

    _language_model = joblib.load(language_path)
    _offensive_model = joblib.load(offensive_path)

    language_metrics_path = BASELINE_ROOT / "language" / "metrics.json"
    offensive_metrics_path = BASELINE_ROOT / "offensive" / "metrics.json"
    if language_metrics_path.exists():
        _language_metrics = json.loads(
            language_metrics_path.read_text(encoding="utf-8")
        )
    if offensive_metrics_path.exists():
        _offensive_metrics = json.loads(
            offensive_metrics_path.read_text(encoding="utf-8")
        )
    hate_path = BASELINE_ROOT / "hate" / "model.joblib"
    if hate_path.exists():
        _hate_model = joblib.load(hate_path)
        hate_metrics_path = BASELINE_ROOT / "hate" / "metrics.json"
        if hate_metrics_path.exists():
            _hate_metrics = json.loads(
                hate_metrics_path.read_text(encoding="utf-8")
            )
    _models_initialized = True
    return True


def models_loaded() -> bool:
    return _load_models()


def _probability(model: Any, text: str) -> tuple[str, float]:
    prediction = str(model.predict([text])[0])
    probabilities = model.predict_proba([text])[0]
    class_ids = list(model.classes_)
    score = float(probabilities[class_ids.index(prediction)])
    return prediction, score


def _conservative_offensive_prediction(model: Any, text: str) -> tuple[str, float]:
    probabilities = model.predict_proba([text])[0]
    class_names = list(model.classes_)
    offensive_index = class_names.index("Offensive")
    offensive_score = float(probabilities[offensive_index])

    if has_direct_insult(text):
        return "Offensive", max(offensive_score, 0.75)
    if offensive_score >= OFFENSIVE_THRESHOLD:
        return "Offensive", offensive_score
    return "Non-offensive", float(probabilities[class_names.index("Non-offensive")])


def _top_features(model: Any, text: str, prediction: str, limit: int = 8) -> list[str]:
    classifier = model.named_steps["classifier"]
    selector = model.named_steps["select"]
    features = model.named_steps["features"]

    transformed = features.transform([text])
    selected_indices = np.asarray(selector.get_support(indices=True))
    transformed_selected = selector.transform(transformed)
    row = transformed_selected.toarray()[0]

    class_names = list(model.classes_)
    class_index = class_names.index(prediction)
    if len(class_names) == 2:
        weights = classifier.coef_[0]
        if class_index == 0:
            weights = -weights
    else:
        weights = classifier.coef_[class_index]

    feature_names = np.asarray(features.get_feature_names_out())
    contributions = {}
    for output_position, input_position in enumerate(selected_indices):
        if row[output_position] == 0:
            continue
        contribution = float(row[output_position] * weights[output_position])
        contributions[str(feature_names[input_position])] = contribution

    ranked = sorted(
        contributions,
        key=lambda name: contributions[name],
        reverse=True,
    )
    return [name for name in ranked[:limit] if contributions[name] > 0]


def analyse_baseline_comment(text: str) -> ManualAnalysisResponse:
    if not _load_models():
        raise RuntimeError("Baseline models are not available")

    normalised = clean_text(text)
    language, language_confidence = _probability(_language_model, normalised)
    malayalam_characters = sum(
        "\u0d00" <= character <= "\u0d7f"
        for character in normalised
    )
    latin_characters = sum(
        character.isascii() and character.isalpha()
        for character in normalised
    )
    if malayalam_characters and latin_characters:
        language = "Mixed-Code"
    elif malayalam_characters:
        language = "Malayalam"
    elif ENGLISH_GREETING_PATTERN.fullmatch(normalised.casefold()):
        language = "English"
    elif len(
        set(re.findall(r"[a-z]+", normalised.casefold()))
        & MALAYALAM_LATIN_MARKERS
    ) >= 2:
        language = "Manglish"
    elif language_confidence < LANGUAGE_CONFIDENCE_THRESHOLD:
        language = "Uncertain"
    offensive, offensive_score = _conservative_offensive_prediction(
        _offensive_model,
        normalised,
    )
    hate_prediction = None
    hate_confidence = None
    if _hate_model is None:
        hate_notice = "No hate/non-hate model is loaded."
    elif language != "English":
        if language == "Uncertain":
            hate_notice = (
                "Hate prediction is unavailable because the language "
                "could not be identified confidently."
            )
        else:
            hate_notice = (
                "Hate prediction is unavailable for this language; "
                "the current hate model is trained on English only."
            )
    else:
        hate_prediction, hate_confidence = _probability(
            _hate_model,
            normalised,
        )
        hate_macro_f1 = (
            _hate_metrics["test"]["macro_f1"] if _hate_metrics else None
        )
        hate_notice = (
            "English-only HateXplain model estimate. "
            f"Test macro F1: {hate_macro_f1:.3f}. "
            "Review predictions before taking action. "
            "A personal insult is not automatically hate speech; "
            "context and target matter."
            if hate_macro_f1 is not None
            else (
                "English-only HateXplain model estimate. Review before use. "
                "A personal insult is not automatically hate speech; "
                "context and target matter."
            )
        )
    confidence = offensive_score

    important_words = _top_features(
        _offensive_model,
        normalised,
        offensive,
    )
    explanation = {
        "method": "TF-IDF Logistic Regression feature weights",
        "important_words": important_words,
        "interpretation": (
            f"The baseline predicts '{offensive}' with class probability "
            f"{offensive_score:.3f}. This is model attribution, not proof "
            "of intent or objective hate."
        ),
    }

    offensive_test_f1 = None
    language_test_f1 = None
    if _offensive_metrics:
        offensive_test_f1 = _offensive_metrics["test"]["macro_f1"]
    if _language_metrics:
        language_test_f1 = _language_metrics["test"]["macro_f1"]

    return ManualAnalysisResponse(
        comment_id="C001",
        original_text=normalised,
        detected_language=language,
        offensive_prediction=offensive,
        hate_prediction=hate_prediction,
        hate_confidence=hate_confidence,
        hate_notice=hate_notice,
        hate_category=None,
        confidence=confidence,
        explanation=explanation,
        model_verified=True,
        notice=(
            "Baseline model prediction. "
            f"Offensive test macro F1: {offensive_test_f1:.3f}. "
            f"Language test macro F1: {language_test_f1:.3f}. "
            "Language is reported as Uncertain when model confidence is low. "
            "Five-category hate classification is not trained."
        ),
    )
