import json

from maenglish.backend.training.prepare_hatexplain import prepare_hatexplain


def test_hatexplain_prep_preserves_official_splits_and_separates_labels(
    tmp_path,
) -> None:
    dataset_path = tmp_path / "dataset.json"
    divisions_path = tmp_path / "post_id_divisions.json"
    dataset_path.write_text(
        json.dumps(
            {
                "hate": {
                    "post_tokens": ["targeted", "hate"],
                    "annotators": [
                        {"label": "hatespeech", "target": ["religion"]},
                        {"label": "hatespeech", "target": ["religion"]},
                        {"label": "offensive", "target": ["religion"]},
                    ],
                },
                "insult": {
                    "post_tokens": ["personal", "insult"],
                    "annotators": [
                        {"label": "offensive", "target": []},
                        {"label": "offensive", "target": []},
                        {"label": "normal", "target": []},
                    ],
                },
                "safe": {
                    "post_tokens": ["safe", "comment"],
                    "annotators": [
                        {"label": "normal", "target": []},
                        {"label": "normal", "target": []},
                        {"label": "offensive", "target": []},
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    divisions_path.write_text(
        json.dumps(
            {
                "train": ["hate"],
                "val": ["insult"],
                "test": ["safe"],
            }
        ),
        encoding="utf-8",
    )

    rows, report = prepare_hatexplain(dataset_path, divisions_path)

    assert [row["split"] for row in rows] == ["train", "dev", "test"]
    assert [row["hate_label"] for row in rows] == [
        "Hate",
        None,
        "Non-Hate",
    ]
    assert [row["broad_abuse_label"] for row in rows] == [
        "Hate/Abusive",
        "",
        "Non-hate",
    ]
    assert [row["identity_hate_label"] for row in rows] == ["", "", ""]
    assert [row["offensive_label"] for row in rows] == [
        "Offensive",
        "Offensive",
        "Non-offensive",
    ]
    assert [row["source_label"] for row in rows] == [
        "hatespeech",
        "offensive",
        "normal",
    ]
    assert rows[0]["hate_category"] == ""
    assert json.loads(rows[0]["target_communities"]) == ["religion"]
    assert report["majority_label_counts"] == {
        "hatespeech": 1,
        "normal": 1,
        "offensive": 1,
    }


def test_hatexplain_prep_excludes_tied_annotations_and_cross_split_duplicates(
    tmp_path,
) -> None:
    dataset_path = tmp_path / "dataset.json"
    divisions_path = tmp_path / "post_id_divisions.json"
    dataset_path.write_text(
        json.dumps(
            {
                "train": {
                    "post_tokens": ["same", "text"],
                    "annotators": [
                        {"label": "normal", "target": []},
                        {"label": "normal", "target": []},
                        {"label": "normal", "target": []},
                    ],
                },
                "duplicate": {
                    "post_tokens": ["same", "text"],
                    "annotators": [
                        {"label": "hatespeech", "target": []},
                        {"label": "hatespeech", "target": []},
                        {"label": "hatespeech", "target": []},
                    ],
                },
                "tie": {
                    "post_tokens": ["ambiguous"],
                    "annotators": [
                        {"label": "normal", "target": []},
                        {"label": "hatespeech", "target": []},
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    divisions_path.write_text(
        json.dumps(
            {
                "train": ["train"],
                "val": ["duplicate"],
                "test": ["tie"],
            }
        ),
        encoding="utf-8",
    )

    rows, report = prepare_hatexplain(dataset_path, divisions_path)

    assert len(rows) == 1
    assert rows[0]["source_id"] == "train"
    assert report["duplicate_text_rows_excluded"] == 1
    assert report["ambiguous_rows_excluded"] == 1
