import unicodedata

from maenglish.backend.schemas import ManualAnalysisResponse


DEMO_TEXT = "Ningal parayunnath sheriyalla"


def normalise_text(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.split()))


def detect_demo_language(text: str) -> str:
    normalised = normalise_text(text)
    has_malayalam = any(
        "\u0d00" <= character <= "\u0d7f"
        for character in normalised
    )
    if has_malayalam:
        return "Malayalam"
    if any(character.isascii() for character in normalised):
        return "Manglish"
    return "Unknown"


def analyse_demo_comment(text: str) -> ManualAnalysisResponse:
    normalised = normalise_text(text)

    if normalised == normalise_text(DEMO_TEXT):
        offensive_prediction = "Likely non-offensive"
        hate_category = None
        explanation = {
            "method": "Demonstration interpretation",
            "important_words": ["Ningal", "parayunnath", "sheriyalla"],
            "interpretation": (
                "The sentence communicates disagreement rather than an "
                "obvious personal attack."
            ),
        }
    else:
        offensive_prediction = "Not model verified"
        hate_category = None
        explanation = {
            "method": "Not available",
            "important_words": [],
            "interpretation": (
                "A trained model is not loaded. This result is illustrative "
                "and must not be used for moderation decisions."
            ),
        }

    return ManualAnalysisResponse(
        comment_id="C001",
        original_text=normalised,
        detected_language=detect_demo_language(normalised),
        offensive_prediction=offensive_prediction,
        hate_category=hate_category,
        confidence=None,
        explanation=explanation,
        model_verified=False,
        notice="Illustrative analysis only; no trained model prediction.",
    )
