import pandas as pd

from maenglish.backend.training.train_offensive import (
    choose_offensive_threshold,
    sample_split,
)


def test_threshold_selection_uses_labeled_development_predictions() -> None:
    labels = [0, 0, 1, 1]
    probabilities = [0.1, 0.6, 0.7, 0.9]

    threshold = choose_offensive_threshold(labels, probabilities)

    assert 0.6 <= threshold <= 0.7


def test_small_training_sample_preserves_both_classes() -> None:
    frame = pd.DataFrame(
        {
            "text": [f"safe {index}" for index in range(90)]
            + [f"offensive {index}" for index in range(10)],
            "offensive_label": ["Non-offensive"] * 90 + ["Offensive"] * 10,
        }
    )

    sample = sample_split(frame, 20, 42)

    assert len(sample) == 20
    assert set(sample["offensive_label"]) == {"Non-offensive", "Offensive"}
