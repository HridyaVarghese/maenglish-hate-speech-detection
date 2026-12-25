import pandas as pd
from pathlib import Path

from maenglish.backend.training.clean_datasets import (
    clean_text,
    merge_verified_seed,
    remove_cross_split_duplicates,
)


def test_clean_text_preserves_malayalam_and_normalises_whitespace() -> None:
    assert clean_text("  മലയാളം   text\n") == "മലയാളം text"


def test_cross_split_duplicate_is_retained_only_in_train() -> None:
    train = pd.DataFrame(
        {
            "text": ["same", "train"],
            "offensive_label": ["Offensive", "Non-offensive"],
            "split": ["train", "train"],
        }
    )
    dev = pd.DataFrame(
        {
            "text": ["same", "dev"],
            "offensive_label": ["Offensive", "Non-offensive"],
            "split": ["dev", "dev"],
        }
    )
    test = pd.DataFrame(
        {
            "text": ["test"],
            "offensive_label": ["Offensive"],
            "split": ["test"],
        }
    )

    cleaned, removed, conflicts = remove_cross_split_duplicates([test, dev, train])

    assert removed == 1
    assert conflicts == 0
    assert cleaned.groupby("split")["text"].apply(list).to_dict() == {
        "dev": ["dev"],
        "test": ["test"],
        "train": ["same", "train"],
    }


def test_cross_split_conflicting_labels_are_removed_everywhere() -> None:
    train = pd.DataFrame(
        {"text": ["ambiguous"], "offensive_label": ["Offensive"], "split": ["train"]}
    )
    test = pd.DataFrame(
        {
            "text": ["ambiguous", "other"],
            "offensive_label": ["Non-offensive", "Offensive"],
            "split": ["test", "test"],
        }
    )

    cleaned, duplicate_count, conflict_count = remove_cross_split_duplicates(
        [train, test]
    )

    assert duplicate_count == 0
    assert conflict_count == 1
    assert cleaned["text"].tolist() == ["other"]


def test_only_human_verified_seed_is_added_to_training(tmp_path: Path) -> None:
    seed_path = tmp_path / "seed.csv"
    seed_path.write_text(
        "text,offensive_label,annotation_status\n"
        "This is safe,Non-offensive,pending_human_review\n"
        "You are stupid,Offensive,human_verified\n",
        encoding="utf-8",
    )
    offensive = pd.DataFrame(
        {
            "id": ["existing-1"],
            "text": ["Existing text"],
            "offensive_label": ["Non-offensive"],
            "source_dataset": ["original"],
            "original_label": ["Not_offensive"],
            "split": ["train"],
        }
    )

    combined, report = merge_verified_seed(offensive, seed_path)

    assert report["seed_rows_added"] == 1
    assert len(combined) == 2
    assert combined.loc[combined["text"] == "You are stupid", "split"].item() == "train"
