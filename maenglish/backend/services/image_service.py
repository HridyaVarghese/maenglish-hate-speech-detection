import io
import os
from functools import lru_cache
from typing import Any

from PIL import Image, ImageEnhance, ImageFilter


def preprocess_image(file_bytes: bytes) -> "Image.Image":
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    image = image.filter(ImageFilter.MedianFilter())
    image = ImageEnhance.Contrast(image).enhance(1.5)
    return image


@lru_cache(maxsize=2)
def _get_reader(gpu_enabled: bool) -> Any:
    import easyocr

    return easyocr.Reader(["en"], gpu=gpu_enabled, verbose=False)


def extract_text_easyocr(file_bytes: bytes) -> tuple[list[str], str]:
    try:
        import numpy as np
    except ImportError:
        return [], "OCR unavailable: install EasyOCR dependencies."

    try:
        image = preprocess_image(file_bytes)
    except (OSError, ValueError) as error:
        return [], f"OCR unavailable: invalid image: {type(error).__name__}"

    try:
        gpu_enabled = os.environ.get("MAENGLISH_GPU", "0") == "1"
        reader = _get_reader(gpu_enabled)
        results = reader.readtext(np.asarray(image), detail=0)
    except ImportError:
        return [], "OCR unavailable: install EasyOCR dependencies."
    except UnicodeEncodeError:
        return [], "OCR unavailable: the console encoding rejected OCR output."
    except Exception as error:
        message = str(error).encode("ascii", "backslashreplace").decode("ascii")
        return [], f"OCR unavailable: {type(error).__name__}: {message[:160]}"
    unique_text = []
    for text in results:
        cleaned = str(text).strip()
        if cleaned and cleaned not in unique_text:
            unique_text.append(cleaned)
    return unique_text, "EasyOCR (English-only)"
