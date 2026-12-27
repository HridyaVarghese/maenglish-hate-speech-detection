import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline

from maenglish.backend.training.label_mapping import (
    HATE_LABEL_SCHEMA_VERSION,
)


TASKS = {
    "offensive": "offensive_label",
    "language": "language",
    "hate": "hate_label",
}

TASK_FILES = {
    "offensive": "offensive_cleaned.csv",
    "language": "language_cleaned.csv",
    "hate": "hatexplain_cleaned.csv",
}

OFFENSIVE_THRESHOLD = 0.55


def build_classifier() -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=120_000,
                ),
            ),
            (
                "character",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=180_000,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            ("select", SelectPercentile(chi2, percentile=80)),
            (
                "classifier",
                LogisticRegression(
                    C=4.0,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def train_task(frame: pd.DataFrame, task: str, target: str, output: Path) -> dict:
    task_frame = frame.loc[frame[target].notna()].copy()
    splits = {
        split: task_frame.loc[task_frame["split"] == split]
        for split in ("train", "dev", "test")
    }
    if any(split.empty for split in splits.values()):
        raise ValueError(f"{task} needs non-empty train, dev, and test splits")

    model = build_classifier()
    model.fit(splits["train"]["text"], splits["train"][target])

    dev_predictions = model.predict(splits["dev"]["text"])
    test_predictions = model.predict(splits["test"]["text"])
    if task == "offensive":
        dev_scores = model.predict_proba(splits["dev"]["text"])
        test_scores = model.predict_proba(splits["test"]["text"])
        offensive_index = list(model.classes_).index("Offensive")
        dev_predictions = [
            "Offensive"
            if score >= OFFENSIVE_THRESHOLD
            else "Non-offensive"
            for score in dev_scores[:, offensive_index]
        ]
        test_predictions = [
            "Offensive"
            if score >= OFFENSIVE_THRESHOLD
            else "Non-offensive"
            for score in test_scores[:, offensive_index]
        ]
    labels = sorted(task_frame[target].unique())

    model_dir = output / task
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")

    metrics = {
        "task": task,
        **(
            {"label_schema": HATE_LABEL_SCHEMA_VERSION}
            if task == "hate"
            else {}
        ),
        "model_type": (
            "word+character TF-IDF with class-weighted Logistic Regression "
            "(C=4.0)"
        ),
        "labels": labels,
        "split_sizes": {name: len(split) for name, split in splits.items()},
        **(
            {"offensive_probability_threshold": OFFENSIVE_THRESHOLD}
            if task == "offensive"
            else {}
        ),
        "development": {
            "accuracy": accuracy_score(splits["dev"][target], dev_predictions),
            "macro_f1": f1_score(
                splits["dev"][target], dev_predictions, average="macro"
            ),
        },
        "test": {
            "accuracy": accuracy_score(splits["test"][target], test_predictions),
            "macro_f1": f1_score(
                splits["test"][target], test_predictions, average="macro"
            ),
            "weighted_f1": f1_score(
                splits["test"][target], test_predictions, average="weighted"
            ),
            "classification_report": classification_report(
                splits["test"][target],
                test_predictions,
                labels=labels,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(
                splits["test"][target],
                test_predictions,
                labels=labels,
            ).tolist(),
        },
    }
    (model_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        default=r"datasets\cleaned",
    )
    parser.add_argument(
        "--output-dir",
        default=r"saved_models\baselines",
    )
    parser.add_argument(
        "--task",
        choices=["all", *TASKS],
        default="all",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    selected_tasks = TASKS if args.task == "all" else {args.task: TASKS[args.task]}
    results = {}

    for task, target in selected_tasks.items():
        dataset_path = data_dir / TASK_FILES[task]
        frame = pd.read_csv(dataset_path, encoding="utf-8")
        results[task] = train_task(frame, task, target, output_dir)

    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
