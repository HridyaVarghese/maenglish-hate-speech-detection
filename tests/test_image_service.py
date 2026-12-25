import io
import sys
from types import SimpleNamespace

from PIL import Image

from maenglish.backend.services import image_service


def test_easyocr_reader_is_reused_for_multiple_frames(monkeypatch) -> None:
    reader_constructions = 0

    class FakeReader:
        def __init__(self, languages, gpu: bool, verbose: bool) -> None:
            nonlocal reader_constructions
            reader_constructions += 1
            assert languages == ["en"]
            assert gpu is False
            assert verbose is False

        def readtext(self, _image, detail: int) -> list[str]:
            assert detail == 0
            return ["visible caption"]

    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=FakeReader))
    monkeypatch.setenv("MAENGLISH_GPU", "0")
    image_service._get_reader.cache_clear()
    image_buffer = io.BytesIO()
    Image.new("RGB", (16, 16), "white").save(image_buffer, format="PNG")
    image_bytes = image_buffer.getvalue()

    try:
        first, _ = image_service.extract_text_easyocr(image_bytes)
        second, _ = image_service.extract_text_easyocr(image_bytes)
    finally:
        image_service._get_reader.cache_clear()

    assert first == second == ["visible caption"]
    assert reader_constructions == 1
