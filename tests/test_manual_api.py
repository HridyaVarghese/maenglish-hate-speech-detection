from fastapi.testclient import TestClient

from maenglish.backend.routes import manual_routes
from maenglish.backend.main import app
from maenglish.backend.services import manual_model_service
from maenglish.backend.services import hate_detection_service
from maenglish.backend.services.social_link_service import (
    ExtractedText,
    SocialContent,
)


client = TestClient(app)


def test_hate_model_unavailable_is_reported_as_uncertain(monkeypatch) -> None:
    monkeypatch.setattr(hate_detection_service, "_load_model", lambda: False)

    prediction, confidence, notice = hate_detection_service.analyse_hate_comment(
        "This is an English comment",
        "English",
    )

    assert prediction == "Uncertain"
    assert confidence is None
    assert "uncertain" in notice.lower()


def test_health_endpoint_reports_missing_model() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["model_status"] in {"baseline_loaded", "not_loaded"}


def test_cors_allows_the_running_frontend_origin() -> None:
    response = client.options(
        "/api/analyze/manual",
        headers={
            "Origin": "http://127.0.0.1:5174",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == (
        "http://127.0.0.1:5174"
    )


def test_manual_demo_result_is_explicitly_unverified() -> None:
    response = client.post(
        "/api/analyze/manual/demo",
        json={"text": "Ningal parayunnath sheriyalla"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["detected_language"] == "Manglish"
    assert payload["offensive_prediction"] == "Likely non-offensive"
    assert payload["model_verified"] is False
    assert "illustrative" in payload["notice"].lower()


def test_other_manual_input_is_not_presented_as_a_prediction() -> None:
    response = client.post(
        "/api/analyze/manual/demo",
        json={"text": "This is an unseen demo comment"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["offensive_prediction"] == "Not model verified"
    assert payload["confidence"] is None


def test_baseline_manual_prediction_uses_trained_models() -> None:
    response = client.post(
        "/api/analyze/manual",
        json={"text": "Ningal parayunnath sheriyalla"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_verified"] is True
    assert payload["detected_language"] == "Manglish"
    assert payload["offensive_prediction"] == "Non-offensive"
    assert payload["confidence"] is not None
    assert payload["hate_category"] is None


def test_short_manglish_phrase_is_not_mislabeled_as_mixed_code() -> None:
    response = client.post(
        "/api/analyze/manual",
        json={"text": "ni pooda"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["detected_language"] == "Manglish"
    assert payload["offensive_prediction"] == "Offensive"
    assert payload["hate_prediction"] == "Uncertain"
    assert payload["review_required"] is True
    assert "English only" in payload["hate_notice"]
    assert payload["hate_category"] is None


def test_english_hate_prediction_abstains_for_legacy_label_schema() -> None:
    response = client.post(
        "/api/analyze/manual",
        json={"text": "I like this movie"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["detected_language"] == "English"
    assert payload["hate_prediction"] == "Uncertain"
    assert payload["hate_confidence"] is None
    assert payload["review_required"] is True


def test_safe_demo_comment_remains_non_offensive() -> None:
    response = client.post(
        "/api/analyze/manual",
        json={"text": "I like this movie"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["offensive_prediction"] == "Non-offensive"


def test_short_english_greetings_are_not_mislabeled_as_manglish() -> None:
    for greeting in ("hello", "helloo", "hi", "hey"):
        response = client.post(
            "/api/analyze/manual",
            json={"text": greeting},
        )
        assert response.status_code == 200
        assert response.json()["detected_language"] == "English"


def test_low_confidence_language_is_not_reported_as_manglish() -> None:
    response = client.post(
        "/api/analyze/manual",
        json={"text": "Rick"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["detected_language"] == "Uncertain"
    assert payload["hate_prediction"] == "Uncertain"
    assert "could not be identified confidently" in payload["hate_notice"]


def test_source_endpoint_uses_same_input_for_text() -> None:
    response = client.post(
        "/api/analyze/source",
        json={"text": "You are stupid"},
    )
    assert response.status_code == 200
    assert response.json()["offensive_prediction"] == "Offensive"


def test_source_endpoint_analyzes_public_link_content(monkeypatch) -> None:
    async def fake_extract(_url: str) -> SocialContent:
        return SocialContent(
            platform="Instagram",
            items=[
                ExtractedText(
                    text="You are stupid",
                    source="comment",
                    comment_id="yt-comment-id",
                    parent_comment_id="yt-parent-id",
                    published_at="2025-01-01T12:00:00Z",
                )
            ],
            note="Only publicly exposed text was analyzed.",
        )

    monkeypatch.setattr(manual_routes, "extract_social_content", fake_extract)
    response = client.post(
        "/api/analyze/source",
        json={"text": "https://www.instagram.com/p/example/"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["summary"]["platform"] == "Instagram"
    assert payload["comments"][0]["offensive_prediction"] == "Offensive"
    assert payload["comments"][0]["content_source"] == "comment"
    assert payload["comments"][0]["comment_id"] == "yt-comment-id"
    assert payload["comments"][0]["parent_comment_id"] == "yt-parent-id"
    assert payload["comments"][0]["published_at"] == "2025-01-01T12:00:00Z"


def test_source_endpoint_includes_pasted_link_comments(monkeypatch) -> None:
    async def fake_extract(_url: str) -> SocialContent:
        return SocialContent(
            platform="Instagram",
            items=[ExtractedText(text="Public caption", source="post_text")],
            note="Platform comments were not fetched.",
        )

    monkeypatch.setattr(manual_routes, "extract_social_content", fake_extract)
    response = client.post(
        "/api/analyze/source",
        json={
            "text": "https://www.instagram.com/p/example/",
            "comments_text": "First pasted comment\nSecond pasted comment",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["summary"]["comments_pasted"] == 2
    assert [item["content_source"] for item in payload["comments"]] == [
        "post_text",
        "pasted_comment",
        "pasted_comment",
    ]
    assert "2 manually pasted comment(s) were analyzed" in (
        payload["summary"]["retrieval_note"]
    )


def test_source_endpoint_rejects_unsupported_links() -> None:
    response = client.post(
        "/api/analyze/source",
        json={"text": "https://example.com/post"},
    )
    assert response.status_code == 422
    assert "supported platform" in response.json()["detail"]


def test_source_endpoint_reports_malformed_links() -> None:
    response = client.post(
        "/api/analyze/source",
        json={"text": "https://[::1"},
    )
    assert response.status_code == 422
    assert "valid public HTTPS" in response.json()["detail"]


def test_confidence_reports_offensive_score_not_language_average(monkeypatch) -> None:
    monkeypatch.setattr(manual_model_service, "_load_models", lambda: True)
    monkeypatch.setattr(
        manual_model_service,
        "_probability",
        lambda _model, _text: ("English", 0.2),
    )
    monkeypatch.setattr(
        manual_model_service,
        "_conservative_offensive_prediction",
        lambda _model, _text: ("Non-offensive", 0.8),
    )
    monkeypatch.setattr(
        manual_model_service,
        "_top_features",
        lambda _model, _text, _prediction: [],
    )

    result = manual_model_service.analyse_baseline_comment("sample text")

    assert result.confidence == 0.8


def test_clear_english_insult_is_not_hidden_by_sparse_baseline() -> None:
    response = client.post(
        "/api/analyze/manual",
        json={"text": "You are stupid"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["offensive_prediction"] == "Offensive"


def test_offensive_prediction_is_separate_from_unavailable_hate_prediction() -> None:
    response = client.post(
        "/api/analyze/manual",
        json={"text": "u are a bad girl"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["offensive_prediction"] == "Offensive"
    assert payload["hate_prediction"] == "Uncertain"
    assert payload["review_required"] is True


def test_malayalam_script_is_reported_as_malayalam() -> None:
    response = client.post(
        "/api/analyze/manual",
        json={"text": "മലയാളം സംസാരിക്കാം"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["detected_language"] == "Malayalam"


def test_post_analysis_and_retrieval() -> None:
    response = client.post(
        "/api/analyze/post",
        json={
            "text": "Community post",
            "caption": "I like this movie",
            "comments": ["You are stupid"],
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["summary"]["total"] == 3
    analysis_id = payload["analysis_id"]

    retrieved = client.get(f"/api/analyze/{analysis_id}")
    assert retrieved.status_code == 200
    stored = retrieved.json()
    assert stored["analysis_id"] == analysis_id
    assert stored["summary"]["hate"] >= 0
    assert stored["summary"]["offensive_not_hate"] >= 0
    assert all(
        isinstance(comment["hate_prediction"], str)
        and isinstance(comment["review_required"], bool)
        for comment in stored["comments"]
    )


def test_pdf_report_download() -> None:
    created = client.post(
        "/api/analyze/post",
        json={"text": "Test report", "comments": ["I like this movie"]},
    )
    analysis_id = created.json()["analysis_id"]
    response = client.get(f"/api/analyze/{analysis_id}/pdf")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/pdf")
    assert response.content.startswith(b"%PDF")


def test_image_upload_rejects_wrong_content_type() -> None:
    response = client.post(
        "/api/analyze/image",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 415
