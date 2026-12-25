import argparse
import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


VALID_LANGUAGES = {"English", "Manglish", "Mixed-Code", "Malayalam"}
OFFENSIVE_LABELS = {
    "Not_offensive": "Non-offensive",
    "Offensive_Targeted_Insult_Individual": "Offensive",
    "Offensive_Untargetede": "Offensive",
    "Offensive_Targeted_Insult_Group": "Offensive",
}


def clean_text(text: object) -> str:
    if text is None or pd.isna(text):
        return ""
    value = html.unescape(str(text))
    value = unicodedata.normalize("NFC", value)
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", value)
    return " ".join(value.split())


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_tabular(path: Path, separator: str) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep=separator,
        header=None,
        names=["text", "original_label", "extra"],
        on_bad_lines="skip",
        encoding="utf-8",
        dtype=str,
    )


def clean_offensive_split(path: Path, split: str) -> tuple[pd.DataFrame, dict]:
    frame = read_tabular(path, "\t")
    rows_parsed = len(frame)
    physical_rows = sum(1 for _ in path.open(encoding="utf-8"))
    frame["text"] = frame["text"].map(clean_text)
    frame["original_label"] = frame["original_label"].fillna("").str.strip()
    frame = frame.loc[
        frame["text"].ne("") & frame["original_label"].isin(OFFENSIVE_LABELS),
        ["text", "original_label"],
    ].copy()
    frame["offensive_label"] = frame["original_label"].map(OFFENSIVE_LABELS)
    frame["source_dataset"] = "DravidianCodeMix-Malayalam-Offensive"
    frame["split"] = split
    frame["id"] = [
        f"offensive-{split}-{index:06d}" for index in range(1, len(frame) + 1)
    ]

    before = len(frame)
    conflicting_texts = set(
        frame.groupby("text")["offensive_label"]
        .nunique()
        .loc[lambda counts: counts.gt(1)]
        .index
    )
    conflict_rows_removed = int(frame["text"].isin(conflicting_texts).sum())
    frame = frame.loc[~frame["text"].isin(conflicting_texts)].copy()
    frame = frame.drop_duplicates(subset=["text"], keep="first")
    report = {
        "physical_rows": physical_rows,
        "rows_parsed": rows_parsed,
        "malformed_rows_skipped": max(0, physical_rows - rows_parsed),
        "rows_used": before,
        "duplicates_removed": before - conflict_rows_removed - len(frame),
        "conflicting_duplicate_texts_removed": len(conflicting_texts),
        "conflicting_duplicate_rows_removed": conflict_rows_removed,
        "label_counts": frame["offensive_label"].value_counts().to_dict(),
    }
    return frame, report


def clean_language_dataset(path: Path) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    rows_read = len(frame)
    frame = frame.loc[:, ["sentence", "language"]].copy()
    frame.columns = ["text", "language"]
    frame["text"] = frame["text"].map(clean_text)
    frame["language"] = frame["language"].fillna("").str.strip()
    usable = frame.loc[
        frame["text"].ne("") & frame["language"].isin(VALID_LANGUAGES)
    ].copy()
    invalid_rows = len(frame) - len(usable)
    frame = usable

    before = len(frame)
    frame = frame.drop_duplicates(subset=["text"], keep="first")
    train_text, remaining_text, train_label, remaining_label = train_test_split(
        frame["text"],
        frame["language"],
        test_size=0.20,
        random_state=42,
        stratify=frame["language"],
    )
    dev_text, test_text, dev_label, test_label = train_test_split(
        remaining_text,
        remaining_label,
        test_size=0.50,
        random_state=42,
        stratify=remaining_label,
    )

    train = pd.DataFrame({"text": train_text, "language": train_label})
    dev = pd.DataFrame({"text": dev_text, "language": dev_label})
    test = pd.DataFrame({"text": test_text, "language": test_label})
    for split_name, split_frame in (
        ("train", train),
        ("dev", dev),
        ("test", test),
    ):
        split_frame["id"] = [
            f"language-{split_name}-{index:06d}"
            for index in range(1, len(split_frame) + 1)
        ]
        split_frame["source_dataset"] = "SeLLaI-Malayalam-English"
        split_frame["split"] = split_name

    cleaned = pd.concat([train, dev, test], ignore_index=True)
    report = {
        "rows_read": rows_read,
        "rows_used": before,
        "duplicates_removed": before - len(frame),
        "empty_or_unknown_label_rows_removed": invalid_rows,
        "label_counts": cleaned["language"].value_counts().to_dict(),
        "split_counts": cleaned["split"].value_counts().to_dict(),
    }
    return cleaned, report


def remove_cross_split_duplicates(
    frames: list[pd.DataFrame],
) -> tuple[pd.DataFrame, int, int]:
    combined = pd.concat(frames, ignore_index=True)
    conflicting_texts = set(
        combined.groupby("text")["offensive_label"]
        .nunique()
        .loc[lambda counts: counts.gt(1)]
        .index
    )
    seen: set[str] = set()
    removed = 0
    cleaned_frames = []
    priority = {"train": 0, "dev": 1, "test": 2}
    ordered = sorted(frames, key=lambda frame: priority[str(frame["split"].iloc[0])])

    for frame in ordered:
        frame = frame.loc[~frame["text"].isin(conflicting_texts)].copy()
        keep_mask = []
        for text in frame["text"]:
            value = fingerprint(text)
            if value in seen:
                keep_mask.append(False)
                removed += 1
            else:
                keep_mask.append(True)
                seen.add(value)
        cleaned_frames.append(frame.loc[keep_mask].copy())

    return pd.concat(cleaned_frames, ignore_index=True), removed, len(conflicting_texts)


def merge_verified_seed(
    offensive: pd.DataFrame,
    seed_path: Path,
) -> tuple[pd.DataFrame, dict]:
    seed = pd.read_csv(seed_path, encoding="utf-8")
    seed_rows_read = len(seed)
    seed = seed.loc[seed["annotation_status"].eq("human_verified")].copy()
    seed["text"] = seed["text"].map(clean_text)
    seed = seed.loc[
        seed["text"].ne("")
        & seed["offensive_label"].isin({"Offensive", "Non-offensive"})
    ].copy()

    existing_text = set(offensive["text"].map(fingerprint))
    seed = seed.loc[
        ~seed["text"].map(fingerprint).isin(existing_text)
    ].copy()

    seed["split"] = "train"
    seed["source_dataset"] = "MaEnglish human-verified seed"
    seed["original_label"] = seed["offensive_label"]
    seed["id"] = [
        f"reviewed-{index:06d}" for index in range(1, len(seed) + 1)
    ]
    seed = seed.loc[
        :,
        [
            "id",
            "text",
            "offensive_label",
            "source_dataset",
            "original_label",
            "split",
        ],
    ]

    return pd.concat([offensive, seed], ignore_index=True), {
        "seed_rows_read": seed_rows_read,
        "seed_rows_added": len(seed),
        "seed_split_counts": seed["split"].value_counts().to_dict(),
        "seed_label_counts": seed["offensive_label"].value_counts().to_dict(),
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=project_root / "datasets" / "source",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "datasets" / "cleaned",
    )
    args = parser.parse_args()

    source = args.source_dir
    dravidian = source / "DravidianCodeMix-2020" / "DravidianCodeMix"
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    offensive_frames = []
    offensive_report = {}
    for split in ("train", "dev", "test"):
        path = dravidian / f"mal_full_offensive_{split}.csv"
        frame, report = clean_offensive_split(path, split)
        offensive_frames.append(frame)
        offensive_report[split] = report

    offensive, cross_split_duplicates, cross_split_conflicts = (
        remove_cross_split_duplicates(offensive_frames)
    )
    offensive_report["cross_split_duplicates_removed"] = cross_split_duplicates
    offensive_report["cross_split_conflicting_texts_removed"] = cross_split_conflicts

    offensive, verified_report = merge_verified_seed(
        offensive,
        project_root / "datasets" / "seed_examples_pending_review.csv",
    )
    offensive_report["human_verified_seed"] = verified_report

    language, language_report = clean_language_dataset(source / "Sellai_Mal_Eng_dataset.csv")

    offensive_path = output / "offensive_cleaned.csv"
    language_path = output / "language_cleaned.csv"
    offensive.to_csv(offensive_path, index=False, encoding="utf-8")
    language.to_csv(language_path, index=False, encoding="utf-8")

    report = {
        "offensive": offensive_report,
        "language": language_report,
        "files": {
            "offensive": str(offensive_path),
            "language": str(language_path),
        },
    }
    report_path = output / "cleaning_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
