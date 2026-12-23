import json
import os
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any


_write_lock = threading.Lock()


def _data_directory() -> Path:
    default_directory = Path(__file__).resolve().parents[2] / "data" / "websites"
    configured_directory = os.getenv("WEBMIND_DATA_DIR")
    return Path(configured_directory).expanduser() if configured_directory else default_directory


def normalize_identifier(identifier: str) -> str | None:
    try:
        return uuid.UUID(identifier).hex
    except (ValueError, AttributeError):
        return None


def save_job(job: dict[str, Any]) -> None:
    job_id = normalize_identifier(str(job.get("job_id", "")))
    if job_id is None:
        raise ValueError("Invalid job identifier.")

    directory = _data_directory()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{job_id}.json"

    with _write_lock:
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=directory,
                prefix=f".{job_id}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = temporary_file.name
                json.dump(job, temporary_file, ensure_ascii=False, indent=2)
            os.replace(temporary_path, target)
        finally:
            if temporary_path and os.path.exists(temporary_path):
                os.unlink(temporary_path)


def load_job(job_id: str) -> dict[str, Any] | None:
    normalized_id = normalize_identifier(job_id)
    if normalized_id is None:
        return None

    job_path = _data_directory() / f"{normalized_id}.json"
    try:
        with job_path.open(encoding="utf-8") as job_file:
            return json.load(job_file)
    except FileNotFoundError:
        return None
