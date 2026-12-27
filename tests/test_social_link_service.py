import asyncio

import httpx

from maenglish.backend.services import social_link_service


def test_social_platform_identification_is_limited_to_supported_domains() -> None:
    assert (
        social_link_service.identify_social_platform(
            "https://www.instagram.com/reel/example/"
        )
        == "Instagram"
    )
    assert (
        social_link_service.identify_social_platform(
            "https://instagram.com.attacker.example/reel/"
        )
        is None
    )


def test_youtube_extraction_reports_that_it_only_analyzed_title(monkeypatch) -> None:
    monkeypatch.delenv("MAENGLISH_YOUTUBE_API_KEY", raising=False)

    async def fake_fetch_json(_client, _url):
        return {"title": "Public video title"}

    monkeypatch.setattr(social_link_service, "_fetch_json", fake_fetch_json)
    content = asyncio.run(
        social_link_service.extract_social_content(
            "https://www.youtube.com/watch?v=public-id"
        )
    )

    assert content.platform == "YouTube"
    assert content.texts == ["Public video title"]
    assert "title" in content.note
    assert "speech" in content.note


def test_instagram_page_metadata_is_not_misreported_as_comment_retrieval(
    monkeypatch,
) -> None:
    async def fake_get_bytes(_client, _url):
        return (
            b'<meta property="og:description" content="public caption">',
            "text/html",
        )

    monkeypatch.setattr(social_link_service, "_get_bytes", fake_get_bytes)
    content = asyncio.run(
        social_link_service.extract_social_content(
            "https://www.instagram.com/reel/public-id/"
        )
    )

    assert content.texts == ["public caption"]
    assert content.comments_retrieved is False
    assert content.comments_analyzed == 0
    assert "comments were not retrieved" in content.note


def test_instagram_public_image_and_video_text_keep_sources_and_timestamps(
    monkeypatch,
) -> None:
    async def fake_get_bytes(_client, _url):
        return (
            b'<meta property="og:description" content="public caption">'
            b'<meta property="og:image" content="https://scontent.cdninstagram.com/image.jpg">'
            b'<meta property="og:video" content="https://cdninstagram.com/video.mp4">',
            "text/html",
        )

    async def fake_download(_client, _url, _platform, media_kind):
        return b"public-media", f"{media_kind}/mp4"

    def fake_video(_video_bytes, _filename):
        return {
            "error": None,
            "frames_processed": 2,
            "frame_texts": [{"text": "frame text", "second": 5.0}],
            "transcript_segments": [{"text": "spoken text", "start": 1.25}],
            "transcription_status": "Whisper completed.",
        }

    monkeypatch.setattr(social_link_service, "_get_bytes", fake_get_bytes)
    monkeypatch.setattr(
        social_link_service,
        "_download_public_media",
        fake_download,
    )
    monkeypatch.setattr(
        social_link_service,
        "extract_text_easyocr",
        lambda _image: (["image text"], "EasyOCR"),
    )
    monkeypatch.setattr(social_link_service, "analyse_video_bytes", fake_video)

    content = asyncio.run(
        social_link_service.extract_social_content(
            "https://www.instagram.com/reel/public-id/"
        )
    )

    assert [item.text for item in content.items] == [
        "public caption",
        "image text",
        "frame text",
        "spoken text",
    ]
    assert [item.source for item in content.items] == [
        "post_text",
        "image_ocr",
        "video_frame_ocr",
        "video_speech",
    ]
    assert content.items[2].timestamp_seconds == 5.0
    assert content.items[3].timestamp_seconds == 1.25
    assert content.image_status == "EasyOCR"
    assert content.video_status == "processed"
    assert content.frames_processed == 2


def test_media_urls_require_https_and_an_approved_cdn() -> None:
    social_link_service._validate_media_url(
        "https://scontent.cdninstagram.com/image.jpg",
        "Instagram",
    )
    try:
        social_link_service._validate_media_url(
            "https://attacker.example/image.jpg",
            "Instagram",
        )
    except social_link_service.SocialContentUnavailable:
        pass
    else:
        raise AssertionError("Unapproved media hosts must not be fetched.")


def test_youtube_comments_are_parsed_from_api_responses(monkeypatch) -> None:
    monkeypatch.setenv("MAENGLISH_YOUTUBE_API_KEY", "test-key")

    class FakeResponse:
        status_code = 200

        @staticmethod
        def json():
            return {
                "items": [
                    {
                        "snippet": {
                            "topLevelComment": {
                                "snippet": {"textDisplay": "A top-level comment"}
                            }
                        },
                        "replies": {
                            "comments": [
                                {"snippet": {"textDisplay": "A reply"}}
                            ]
                        },
                    }
                ]
            }

    class FakeClient:
        async def get(self, _url, params):
            assert params["videoId"] == "dQw4w9WgXcQ"
            return FakeResponse()

    comments, status = asyncio.run(
        social_link_service._fetch_youtube_comments(
            FakeClient(),
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        )
    )

    assert status == "retrieved"
    assert [comment.text for comment in comments] == [
        "A top-level comment",
        "A reply",
    ]


def test_youtube_fetches_paged_threads_and_additional_replies(monkeypatch) -> None:
    monkeypatch.setenv("MAENGLISH_YOUTUBE_API_KEY", "test-key")
    monkeypatch.setenv("MAENGLISH_MAX_YOUTUBE_COMMENTS", "20")

    def comment(comment_id, text, parent_id=None):
        snippet = {
            "textDisplay": text,
            "publishedAt": "2025-01-01T12:00:00Z",
        }
        if parent_id:
            snippet["parentId"] = parent_id
        return {"id": comment_id, "snippet": snippet}

    class FakeResponse:
        status_code = 200

        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

    class FakeClient:
        async def get(self, url, params):
            if url.endswith("commentThreads"):
                assert params["videoId"] == "dQw4w9WgXcQ"
                if params.get("pageToken") == "video-page-2":
                    return FakeResponse(
                        {"items": [{"snippet": {"topLevelComment": comment(
                            "top-2",
                            "Second top-level comment",
                        )}}]}
                    )
                return FakeResponse(
                    {
                        "items": [
                            {
                                "snippet": {
                                    "topLevelComment": comment(
                                        "top-1",
                                        "First top-level comment",
                                    ),
                                    "totalReplyCount": 3,
                                },
                                "replies": {
                                    "comments": [
                                        comment("reply-1", "Embedded reply", "top-1")
                                    ]
                                },
                            }
                        ],
                        "nextPageToken": "video-page-2",
                    }
                )

            assert params["parentId"] == "top-1"
            if params.get("pageToken") == "reply-page-2":
                return FakeResponse(
                    {"items": [comment("reply-3", "Third reply", "top-1")]}
                )
            return FakeResponse(
                {
                    "items": [
                        comment("reply-1", "Embedded reply", "top-1"),
                        comment("reply-2", "Second reply", "top-1"),
                    ],
                    "nextPageToken": "reply-page-2",
                }
            )

    comments, status = asyncio.run(
        social_link_service._fetch_youtube_comments(
            FakeClient(),
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        )
    )

    assert status == "retrieved"
    assert [item.comment_id for item in comments] == [
        "top-1",
        "reply-1",
        "reply-2",
        "reply-3",
        "top-2",
    ]
    assert comments[1].parent_comment_id == "top-1"
    assert comments[1].published_at == "2025-01-01T12:00:00Z"


def test_youtube_limit_reports_partial_results(monkeypatch) -> None:
    monkeypatch.setenv("MAENGLISH_YOUTUBE_API_KEY", "test-key")
    monkeypatch.setenv("MAENGLISH_MAX_YOUTUBE_COMMENTS", "1")

    class FakeResponse:
        status_code = 200

        @staticmethod
        def json():
            return {
                "items": [
                    {
                        "snippet": {
                            "topLevelComment": {
                                "id": "first",
                                "snippet": {"textDisplay": "First comment"},
                            }
                        }
                    },
                    {
                        "snippet": {
                            "topLevelComment": {
                                "id": "second",
                                "snippet": {"textDisplay": "Second comment"},
                            }
                        }
                    },
                ]
            }

    class FakeClient:
        async def get(self, _url, params):
            assert params["maxResults"] == "1"
            return FakeResponse()

    comments, status = asyncio.run(
        social_link_service._fetch_youtube_comments(
            FakeClient(),
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        )
    )

    assert status == "partial"
    assert [item.comment_id for item in comments] == ["first"]


def test_youtube_partial_comment_fetch_reports_retrieved_items(monkeypatch) -> None:
    monkeypatch.setenv("MAENGLISH_YOUTUBE_API_KEY", "test-key")

    class FakeResponse:
        status_code = 200

        @staticmethod
        def json():
            return {
                "items": [
                    {
                        "snippet": {
                            "topLevelComment": {
                                "snippet": {"textDisplay": "Fetched comment"}
                            }
                        }
                    }
                ],
                "nextPageToken": "next-page",
            }

    class FakeClient:
        calls = 0

        async def get(self, _url, params):
            assert params["videoId"] == "dQw4w9WgXcQ"
            self.calls += 1
            if self.calls == 1:
                return FakeResponse()
            raise httpx.ReadTimeout("request timed out")

    comments, status = asyncio.run(
        social_link_service._fetch_youtube_comments(
            FakeClient(),
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        )
    )

    assert status == "partial"
    assert [comment.text for comment in comments] == ["Fetched comment"]
