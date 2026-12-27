import argparse
from pathlib import Path

import pandas as pd

from maenglish.backend.training.label_mapping import (
    hate_label_from_broad_abuse,
)


REQUIRED_COLUMNS = {
    "text",
    "language",
    "offensive_label",
    "broad_abuse_label",
    "annotation_status",
}


def map_broad_abuse_labels(frame: pd.DataFrame) -> pd.DataFrame:
    missing_columns = REQUIRED_COLUMNS - set(frame.columns)
    if missing_columns:
        raise ValueError(
            "Broad-abuse dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    mapped = frame.copy()
    mapped["hate_label"] = mapped["broad_abuse_label"].map(
        lambda value: (
            "Uncertain"
            if pd.isna(value)
            else hate_label_from_broad_abuse(str(value))
        )
    )
    if "identity_hate_label" not in mapped.columns:
        mapped["identity_hate_label"] = ""
    return mapped


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Map broad-abuse labels to the project's operational hate label. "
            "This does not train a model."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("datasets/review/broad_abuse_review.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/review/broad_abuse_review.csv"),
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.input, encoding="utf-8-sig")
    mapped = map_broad_abuse_labels(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mapped.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(
        mapped["hate_label"].value_counts(dropna=False)
        .sort_index()
        .to_json()
    )


if __name__ == "__main__":
    main()
