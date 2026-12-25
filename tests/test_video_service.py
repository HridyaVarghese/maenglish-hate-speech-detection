from types import SimpleNamespace

from maenglish.backend.services import video_service


class FakeCapture:
    def __init__(self, _path: str) -> None:
        self.read_count = 0

    def isOpened(self) -> bool:
        return True

    def get(self, property_id: int) -> float:
        if property_id == video_service.cv2.CAP_PROP_FPS:
            return 25.0
        if property_id == video_service.cv2.CAP_PROP_FRAME_COUNT:
            return 25.0
        return 0.0

    def set(self, _property_id: int, _value: int) -> None:
        return None

    def read(self) -> tuple[bool, object]:
        self.read_count += 1
        return (self.read_count == 1, object())

    def release(self) -> None:
        return None


def test_video_ocr_runs_when_transcription_is_disabled(monkeypatch) -> None:
    monkeypatch.setenv("MAENGLISH_TRANSCRIPTION", "0")
    monkeypatch.setattr(video_service.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(
        video_service.cv2,
        "imencode",
        lambda _extension, _frame: (True, SimpleNamespace(tobytes=lambda: b"frame")),
    )
    monkeypatch.setattr(
        video_service,
        "extract_text_easyocr",
        lambda _image: (["visible caption"], "EasyOCR"),
    )

    result = video_service.analyse_video_bytes(b"video", "clip.mp4")

    assert result["frames_processed"] == 1
    assert result["ocr_text"] == ["visible caption"]
    assert result["transcription_status"].startswith("Whisper transcription disabled")
