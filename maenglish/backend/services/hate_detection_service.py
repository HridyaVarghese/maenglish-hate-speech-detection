import json
from pathlib import Path
from typing import Any

import joblib

from maenglish.backend.training.label_mapping import (
    HATE_LABEL_SCHEMA_VERSION,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
HATE_MODEL_ROOT = PROJECT_ROOT / "saved_models" / "baselines" / "hate"
_model: Any | None = None
_metrics: dict[str, Any] | None = None
_initialized = False
_unavailable_notice = "No hate/non-hate model is available."


def _load_model() -> bool:
    global _model, _metrics, _initialized, _unavailable_notice
    if _initialized:
        return _model is not None

    model_path = HATE_MODEL_ROOT / "model.joblib"
    if not model_path.exists():
        _unavailable_notice = "No hate/non-hate model is available."
        _initialized = True
        return False

    metrics_path = HATE_MODEL_ROOT / "metrics.json"
    if not metrics_path.exists():
        _unavailable_notice = (
            "Hate prediction is uncertain because the model has no label-schema "
            "metadata. Retrain it using the operational broad-abuse labels."
        )
        _initialized = True
        return False
    _metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if _metrics.get("label_schema") != HATE_LABEL_SCHEMA_VERSION:
        _unavailable_notice = (
            "Hate prediction is uncertain because the loaded model uses a "
            "legacy label mapping. Retrain it using verified broad-abuse labels."
        )
        _initialized = True
        return False

    _model = joblib.load(model_path)
    _initialized = True
    return True


def analyse_hate_comment(
    text: str,
    language: str,
) -> tuple[str, float | None, str]:
    if language != "English":
        if language == "Uncertain":
            return (
                "Uncertain",
                None,
                "Hate prediction is uncertain because the language could not "
                "be identified confidently.",
            )
        return (
            "Uncertain",
            None,
            "Hate prediction is uncertain; the available hate model is trained "
            "on English only.",
        )

    if not _load_model():
        return (
            "Uncertain",
            None,
            _unavailable_notice,
        )

    prediction = str(_model.predict([text])[0])
    probabilities = _model.predict_proba([text])[0]
    confidence = float(probabilities[list(_model.classes_).index(prediction)])
    macro_f1 = _metrics.get("test", {}).get("macro_f1") if _metrics else None
    if macro_f1 is None:
        notice = (
            "English-only hate model estimate. Review before use. A personal "
            "insult is not automatically hate speech; context and target matter."
        )
    else:
        notice = (
            f"English-only HateXplain model estimate. Test macro F1: "
            f"{macro_f1:.3f}. Review predictions before taking action. A "
            "personal insult is not automatically hate speech; context and "
            "target matter."
        )
    return prediction, confidence, notice
