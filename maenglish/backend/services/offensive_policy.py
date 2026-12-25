import re


_DIRECT_INSULT_PATTERNS = (
    r"\b(stupid|idiot|moron|dumb|loser|useless|bastard|asshole|bitch)\b",
    r"\b(fuck|shit|screw)\b",
    r"\b(mythavane|manda|poori|thendi|kutta|myre|patti)\b",
    r"\b(?:you(?:\s+are|'re)|u\s+are)\s+(?:a\s+)?bad\s+(?:girl|boy|person)\b",
)


def has_direct_insult(text: str) -> bool:
    lowered = text.casefold()
    return any(
        re.search(pattern, lowered)
        for pattern in _DIRECT_INSULT_PATTERNS
    )
