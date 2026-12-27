import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from maenglish.backend.training.clean_datasets import clean_text
from maenglish.backend.training.label_mapping import (
    hate_label_from_broad_abuse,
)


LABELS = {"hatespeech", "offensive", "normal"}
SPLIT_NAMES = {"train": "train", "val": "dev", "test": "test"}
OUTPUT_COLUMNS = [
    "text",
    "language",
    "broad_abuse_label",
    "hate_label",
    "identity_hate_label",
    "hate_category",
    "offensive_label",
    "source_label",
    "target_communities",
    "platform",
    "content_type",
    "annotation_status",
    "source_dataset",
    "source_split",
    "split",
    "source_id",
    "annotator_count",
    "source_vote_counts",
]


def _majority_label(annotations: object) -> tuple[str | None, list[dict[str, Any]]]:
    if not isinstance(annotations, list):
        return None, []

    valid_annotations = [
        item
        for item in annotations
        if isinstance(item, dict) and item.get("label") in LABELS
    ]
    votes = Counter(item["label"] for item in valid_annotations)
    if not votes:
        return None, valid_annotations
    majority_label, majority_votes = votes.most_common(1)[0]
    if majority_votes <= len(valid_annotations) / 2:
        return None, valid_annotations
    return majority_label, valid_annotations


def prepare_hatexplain(
    dataset_path: Path,
    divisions_path: Path,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    divisions = json.loads(divisions_path.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    seen_text: set[str] = set()
    report: dict[str, object] = {
        "source": "HateXplain",
        "source_license": "CC-BY-4.0",
        "rows_by_split": {},
        "majority_label_counts": {},
        "ambiguous_rows_excluded": 0,
        "duplicate_text_rows_excluded": 0,
        "missing_or_invalid_rows_excluded": 0,
    }
    label_counts: Counter[str] = Counter()
    rows_by_split: Counter[str] = Counter()

    for source_split, split in SPLIT_NAMES.items():
        ids = divisions.get(source_split, [])
        if not isinstance(ids, list):
            raise ValueError(f"Expected a list of IDs for split {source_split}")
        for post_id in ids:
            record = dataset.get(post_id)
            if not isinstance(record, dict):
                report["missing_or_invalid_rows_excluded"] += 1
                continue

            tokens = record.get("post_tokens")
            if not isinstance(tokens, list):
                report["missing_or_invalid_rows_excluded"] += 1
                continue
            text = clean_text(" ".join(str(token) for token in tokens))
            if not text:
                report["missing_or_invalid_rows_excluded"] += 1
                continue

            label, annotations = _majority_label(record.get("annotators"))
            if label is None:
                report["ambiguous_rows_excluded"] += 1
                continue
            if text.casefold() in seen_text:
                report["duplicate_text_rows_excluded"] += 1
                continue
            seen_text.add(text.casefold())

            majority_annotations = [
                annotation
                for annotation in annotations
                if annotation["label"] == label
            ]
            targets = sorted(
                {
                    target
                    for annotation in majority_annotations
                    for target in annotation.get("target", [])
                    if isinstance(target, str) and target.strip()
                }
            )
            votes = Counter(annotation["label"] for annotation in annotations)
            broad_abuse_label = {
                "hatespeech": "Hate/Abusive",
                "normal": "Non-hate",
            }.get(label, "")
            rows.append(
                {
                    "text": text,
                    "language": "English",
                    "broad_abuse_label": broad_abuse_label,
                    "hate_label": (
                        hate_label_from_broad_abuse(broad_abuse_label)
                        if broad_abuse_label
                        else None
                    ),
                    "identity_hate_label": "",
                    "hate_category": "",
                    "offensive_label": (
                        "Non-offensive" if label == "normal" else "Offensive"
                    ),
                    "source_label": label,
                    "target_communities": json.dumps(
                        targets,
                        ensure_ascii=False,
                    ),
                    "platform": "Twitter/Gab",
                    "content_type": "post",
                    "annotation_status": "source_majority_voted",
                    "source_dataset": "HateXplain",
                    "source_split": source_split,
                    "split": split,
                    "source_id": str(post_id),
                    "annotator_count": len(annotations),
                    "source_vote_counts": json.dumps(
                        dict(sorted(votes.items())),
                        sort_keys=True,
                    ),
                }
            )
            rows_by_split[split] += 1
            label_counts[label] += 1

    report["rows_by_split"] = dict(sorted(rows_by_split.items()))
    report["majority_label_counts"] = dict(sorted(label_counts.items()))
    return rows, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert the licensed HateXplain source files into MaEnglish CSV."
    )
    parser.add_argument(
        "--input-dir",
        default=r"datasets\raw\hatexplain",
    )
    parser.add_argument(
        "--output",
        default=r"datasets\cleaned\hatexplain_cleaned.csv",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_path = Path(args.output)
    rows, report = prepare_hatexplain(
        input_dir / "dataset.json",
        input_dir / "post_id_divisions.json",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    report["output_file"] = str(output_path)
    report_path = output_path.with_name("hatexplain_cleaning_report.json")
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
