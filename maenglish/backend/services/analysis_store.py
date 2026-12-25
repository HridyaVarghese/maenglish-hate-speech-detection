import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
JSON_STORE = PROJECT_ROOT / "data" / "analyses.json"


def _json_records() -> dict[str, dict[str, Any]]:
    if not JSON_STORE.exists():
        return {}
    try:
        return json.loads(JSON_STORE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _mongo_collection():
    uri = os.environ.get("MAENGLISH_MONGO_URI")
    if not uri:
        return None
    try:
        from pymongo import MongoClient

        database_name = os.environ.get("MAENGLISH_MONGO_DATABASE", "maenglish")
        client = MongoClient(uri, serverSelectionTimeoutMS=1500)
        client.admin.command("ping")
        return client[database_name]["analyses"]
    except Exception:
        return None


def save_analysis(record: dict[str, Any]) -> None:
    collection = _mongo_collection()
    if collection is not None:
        collection.replace_one(
            {"analysis_id": record["analysis_id"]},
            record,
            upsert=True,
        )
        return

    JSON_STORE.parent.mkdir(parents=True, exist_ok=True)
    records = _json_records()
    records[record["analysis_id"]] = record
    JSON_STORE.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def get_analysis(analysis_id: str) -> dict[str, Any] | None:
    collection = _mongo_collection()
    if collection is not None:
        record = collection.find_one({"analysis_id": analysis_id})
        if record:
            record.pop("_id", None)
            return record
        return None
    return _json_records().get(analysis_id)
