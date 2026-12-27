import json

from maenglish.backend.services import hate_detection_service


def test_legacy_hate_model_is_not_used_for_broad_abuse_predictions(
    tmp_path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"legacy model placeholder")
    (tmp_path / "metrics.json").write_text(
        json.dumps({"task": "hate", "labels": ["Hate", "Non-Hate"]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(hate_detection_service, "HATE_MODEL_ROOT", tmp_path)
    monkeypatch.setattr(hate_detection_service, "_model", None)
    monkeypatch.setattr(hate_detection_service, "_metrics", None)
    monkeypatch.setattr(hate_detection_service, "_initialized", False)

    prediction, confidence, notice = hate_detection_service.analyse_hate_comment(
        "This is an English comment",
        "English",
    )

    assert prediction == "Uncertain"
    assert confidence is None
    assert "legacy label mapping" in notice
