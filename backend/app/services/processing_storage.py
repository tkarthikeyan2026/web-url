import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.services.storage import normalize_identifier

_write_lock = threading.Lock()


def processed_job_directory(job_id: str) -> Path:
    normalized_id = normalize_identifier(job_id)
    if normalized_id is None:
        raise ValueError("Invalid job identifier.")

    default_directory = Path(__file__).resolve().parents[2] / "data" / "processed"
    configured_directory = os.getenv("WEBMIND_PROCESSED_DATA_DIR")
    root = Path(configured_directory).expanduser() if configured_directory else default_directory
    return root / normalized_id


def _read_json(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as data_file:
            return json.load(data_file)
    except FileNotFoundError:
        return None


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = temporary_file.name
            json.dump(value, temporary_file, ensure_ascii=False, indent=2)
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def load_processing_metadata(job_id: str) -> dict[str, Any] | None:
    metadata = _read_json(processed_job_directory(job_id) / "metadata.json")
    return metadata


def save_processing_metadata(job_id: str, metadata: dict[str, Any]) -> None:
    path = processed_job_directory(job_id) / "metadata.json"
    with _write_lock:
        _write_json(path, metadata)


def load_chunks(job_id: str) -> list[dict[str, Any]] | None:
    chunks = _read_json(processed_job_directory(job_id) / "chunks.json")
    return chunks


def save_chunks(job_id: str, chunks: list[dict[str, Any]]) -> None:
    path = processed_job_directory(job_id) / "chunks.json"
    with _write_lock:
        _write_json(path, chunks)


def save_embeddings(job_id: str, embeddings: np.ndarray) -> None:
    path = processed_job_directory(job_id) / "embeddings.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=".embeddings.",
            suffix=".npy",
            delete=False,
        ) as temporary_file:
            temporary_path = temporary_file.name
            np.save(temporary_file, embeddings, allow_pickle=False)
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def load_embeddings(job_id: str) -> np.ndarray | None:
    path = processed_job_directory(job_id) / "embeddings.npy"
    try:
        return np.load(path, allow_pickle=False)
    except FileNotFoundError:
        return None


def clear_processed_artifacts(job_id: str) -> None:
    job_directory = processed_job_directory(job_id)
    for filename in ("chunks.json", "embeddings.npy"):
        artifact = job_directory / filename
        if artifact.exists():
            artifact.unlink()
