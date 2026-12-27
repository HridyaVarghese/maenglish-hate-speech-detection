import pandas as pd
import pytest

from maenglish.backend.training.label_mapping import (
    hate_label_from_broad_abuse,
)
from maenglish.backend.training.prepare_broad_abuse import (
    map_broad_abuse_labels,
)


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Hate/Abusive", "Hate"),
        (" hate / abusive ", "Hate"),
        ("Non-hate", "Non-Hate"),
        ("Non-abusive", "Non-Hate"),
        ("Uncertain", "Uncertain"),
        ("", "Uncertain"),
    ],
)
def test_broad_abuse_labels_map_to_operational_hate_labels(
    label: str,
    expected: str,
) -> None:
    assert hate_label_from_broad_abuse(label) == expected


def test_mapping_is_language_independent_and_keeps_other_labels_separate() -> None:
    frame = pd.DataFrame(
        {
            "text": ["manglish", "മലയാളം", "English", "mixed"],
            "language": ["Manglish", "Malayalam", "English", "Mixed-Code"],
            "offensive_label": [
                "Offensive",
                "Offensive",
                "Non-offensive",
                "Offensive",
            ],
            "broad_abuse_label": [
                "Hate/Abusive",
                "Hate/Abusive",
                "Non-hate",
                "Non-hate",
            ],
            "identity_hate_label": ["", "", "Uncertain", ""],
            "annotation_status": ["pending_human_review"] * 4,
        }
    )

    mapped = map_broad_abuse_labels(frame)

    assert mapped["hate_label"].tolist() == [
        "Hate",
        "Hate",
        "Non-Hate",
        "Non-Hate",
    ]
    assert mapped["offensive_label"].tolist() == frame["offensive_label"].tolist()
    assert (
        mapped["identity_hate_label"].tolist()
        == frame["identity_hate_label"].tolist()
    )
    assert mapped["annotation_status"].tolist() == [
        "pending_human_review"
    ] * 4


def test_unknown_broad_abuse_label_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported broad_abuse_label"):
        hate_label_from_broad_abuse("maybe offensive")
