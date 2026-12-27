import re


HATE_LABEL_SCHEMA_VERSION = "operational_broad_abuse_v1"


def hate_label_from_broad_abuse(label: str | None) -> str:
    normalized = (label or "").strip().casefold()
    normalized = re.sub(r"\s*/\s*", "/", normalized)
    normalized = re.sub(r"\s+", " ", normalized)

    if normalized in {"hate/abusive", "abusive", "hate"}:
        return "Hate"
    if normalized in {"non-hate", "nonhate", "non-abusive", "nonabusive"}:
        return "Non-Hate"
    if normalized in {"", "uncertain"}:
        return "Uncertain"
    raise ValueError(f"Unsupported broad_abuse_label value: {label!r}")
