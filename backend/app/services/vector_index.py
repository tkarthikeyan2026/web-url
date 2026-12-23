import json
import logging
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.services.embeddings import (
    EMBEDDING_DIMENSION,
    MODEL_NAME,
    EmbeddingModelError,
    encode_texts,
)
from app.services.processing_storage import (
    load_chunks,
    load_embeddings,
    load_processing_metadata,
)
from app.services.storage import normalize_identifier

logger = logging.getLogger(__name__)
_index_lock = threading.RLock()


class VectorIndexError(RuntimeError):
    pass


class IndexNotCreatedError(VectorIndexError):
    pass


class IndexInputError(VectorIndexError):
    pass


class IndexCorruptError(VectorIndexError):
    pass


def vector_index_directory(job_id: str) -> Path:
    normalized_id = normalize_identifier(job_id)
    if normalized_id is None:
        raise ValueError("Invalid job identifier.")

    default_directory = Path(__file__).resolve().parents[2] / "data" / "vector_indexes"
    configured_directory = os.getenv("WEBMIND_VECTOR_INDEX_DIR")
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


def _write_index(path: Path, index: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=".index.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = temporary_file.name
        faiss.write_index(index, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _empty_status(job_id: str, status: str = "not_created") -> dict[str, Any]:
    return {
        "job_id": normalize_identifier(job_id) or job_id,
        "index_status": status,
        "total_vectors": 0,
        "embedding_dimension": 0,
        "embedding_model": MODEL_NAME,
        "created_at": None,
    }


def _load_index_bundle(
    job_id: str,
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    directory = vector_index_directory(job_id)
    info_path = directory / "index_info.json"
    metadata_path = directory / "vector_metadata.json"
    index_path = directory / "index.faiss"

    try:
        info = _read_json(info_path)
        if info is None:
            if any(path.exists() for path in (metadata_path, index_path)):
                raise IndexCorruptError("Vector index files exist without index metadata.")
            raise IndexNotCreatedError("A search index has not been created for this job.")

        vector_metadata = _read_json(metadata_path)
        if not isinstance(info, dict) or not isinstance(vector_metadata, list):
            raise IndexCorruptError("Vector index metadata is missing or malformed.")
        if info.get("job_id") != normalize_identifier(job_id):
            raise IndexCorruptError("Vector index belongs to a different crawl job.")
        if info.get("index_status") != "ready":
            raise IndexCorruptError("Vector index is not marked ready.")
        if info.get("embedding_model") != MODEL_NAME:
            raise IndexCorruptError("Vector index was created with an unsupported model.")
        if info.get("embedding_dimension") != EMBEDDING_DIMENSION:
            raise IndexCorruptError("Vector index has an unexpected embedding dimension.")

        index = faiss.read_index(str(index_path))
        total_vectors = info.get("total_vectors")
        if (
            not isinstance(total_vectors, int)
            or total_vectors < 1
            or index.d != EMBEDDING_DIMENSION
            or index.ntotal != total_vectors
            or len(vector_metadata) != total_vectors
            or index.metric_type != faiss.METRIC_INNER_PRODUCT
        ):
            raise IndexCorruptError("Vector index dimensions or vector counts do not match.")

        for position, item in enumerate(vector_metadata):
            if (
                not isinstance(item, dict)
                or item.get("position") != position
                or not item.get("chunk_id")
                or not isinstance(item.get("chunk_text"), str)
                or not isinstance(item.get("page_url"), str)
                or not isinstance(item.get("page_title"), str)
                or type(item.get("chunk_index")) is not int
            ):
                raise IndexCorruptError("Vector-to-chunk metadata mapping is invalid.")
        if len({item["chunk_id"] for item in vector_metadata}) != total_vectors:
            raise IndexCorruptError("Vector metadata contains duplicate chunk IDs.")
        return index, vector_metadata, info
    except (IndexCorruptError, IndexNotCreatedError):
        raise
    except (OSError, ValueError, TypeError, json.JSONDecodeError, RuntimeError) as exc:
        raise IndexCorruptError("Vector index files are missing or corrupted.") from exc


def get_vector_index_status(job_id: str) -> dict[str, Any]:
    normalized_id = normalize_identifier(job_id)
    if normalized_id is None:
        raise ValueError("Invalid job identifier.")

    with _index_lock:
        try:
            _, _, info = _load_index_bundle(normalized_id)
            return {
                key: info[key]
                for key in (
                    "job_id",
                    "index_status",
                    "total_vectors",
                    "embedding_dimension",
                    "embedding_model",
                    "created_at",
                )
            }
        except IndexNotCreatedError:
            return _empty_status(normalized_id)
        except IndexCorruptError:
            try:
                info = _read_json(
                    vector_index_directory(normalized_id) / "index_info.json"
                )
            except (OSError, ValueError, TypeError):
                info = None
            status = _empty_status(normalized_id, "corrupted")
            if isinstance(info, dict):
                for key in ("total_vectors", "embedding_dimension", "embedding_model", "created_at"):
                    if key in info:
                        status[key] = info[key]
            return status


def _prepare_vectors_and_metadata(
    job_id: str,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    try:
        processing_info = load_processing_metadata(job_id)
        chunks = load_chunks(job_id)
        vectors = load_embeddings(job_id)
    except (OSError, ValueError, TypeError, EOFError) as exc:
        raise IndexInputError("Processed chunks or embeddings are missing or corrupted.") from exc
    if processing_info is None:
        raise IndexInputError("Website content has not been processed yet.")
    if not isinstance(processing_info, dict):
        raise IndexInputError("Processing metadata is malformed.")
    if processing_info.get("processing_status") not in {
        "completed",
        "completed_with_errors",
    }:
        raise IndexInputError("Website content processing must complete before indexing.")
    if processing_info.get("model_name") != MODEL_NAME:
        raise IndexInputError("Processed embeddings were generated by an unsupported model.")

    if not isinstance(chunks, list) or vectors is None:
        raise IndexInputError("Processed chunks or embeddings are missing.")
    if not chunks:
        raise IndexInputError("There are no embeddings to index.")

    try:
        matrix = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise IndexInputError("Stored embeddings are not a valid numeric matrix.") from exc
    if matrix.ndim != 2 or matrix.shape[1] != EMBEDDING_DIMENSION:
        raise IndexInputError(
            f"Stored embeddings must have {EMBEDDING_DIMENSION} dimensions."
        )
    if matrix.shape[0] != len(chunks):
        raise IndexInputError("Embedding count does not match the stored chunk count.")
    if processing_info.get("total_chunks") not in (None, len(chunks)):
        raise IndexInputError("Processed metadata has an inconsistent chunk count.")
    if processing_info.get("embedding_dimension") != EMBEDDING_DIMENSION:
        raise IndexInputError("Processed metadata has an unexpected embedding dimension.")

    chunk_ids: list[str] = []
    vector_metadata: list[dict[str, Any]] = []
    for position, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise IndexInputError(f"Chunk metadata at position {position} is invalid.")
        chunk_id = chunk.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id:
            raise IndexInputError(f"Chunk ID at position {position} is missing.")
        if type(chunk.get("chunk_index")) is not int:
            raise IndexInputError(f"Chunk index for {chunk_id} is invalid.")
        if chunk.get("job_id") != normalize_identifier(job_id):
            raise IndexInputError(f"Chunk {chunk_id} belongs to a different job.")
        if not isinstance(chunk.get("chunk_text"), str) or not chunk["chunk_text"].strip():
            raise IndexInputError(f"Chunk {chunk_id} has no searchable text.")
        if not isinstance(chunk.get("page_url"), str) or not chunk["page_url"].strip():
            raise IndexInputError(f"Source URL for chunk {chunk_id} is missing.")
        if not isinstance(chunk.get("page_title"), str):
            raise IndexInputError(f"Page title for chunk {chunk_id} is invalid.")
        chunk_ids.append(chunk_id)
        vector_metadata.append(
            {
                "position": position,
                "chunk_id": chunk_id,
                "page_url": chunk["page_url"],
                "page_title": chunk["page_title"],
                "chunk_index": chunk.get("chunk_index"),
                "chunk_text": chunk["chunk_text"],
            }
        )

    if len(set(chunk_ids)) != len(chunk_ids):
        raise IndexInputError("Chunk IDs must be unique within a website job.")
    recorded_chunk_ids = processing_info.get("embedding_chunk_ids")
    if recorded_chunk_ids is not None and recorded_chunk_ids != chunk_ids:
        raise IndexInputError("Embedding order does not match the stored chunk order.")
    if not np.isfinite(matrix).all():
        raise IndexInputError("Stored embeddings contain non-finite values.")

    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise IndexInputError("Stored embeddings contain an empty vector.")
    matrix = np.ascontiguousarray(matrix / norms, dtype=np.float32)
    return matrix, vector_metadata


def create_vector_index(job_id: str) -> dict[str, Any]:
    normalized_id = normalize_identifier(job_id)
    if normalized_id is None:
        raise ValueError("Invalid job identifier.")

    with _index_lock:
        try:
            _, _, existing_info = _load_index_bundle(normalized_id)
            return existing_info
        except IndexNotCreatedError:
            pass
        except IndexCorruptError:
            logger.warning("Rebuilding corrupted vector index for job %s", normalized_id)

        vectors, vector_metadata = _prepare_vectors_and_metadata(normalized_id)
        try:
            index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
            index.add(vectors)
        except RuntimeError as exc:
            raise VectorIndexError("FAISS could not build the vector index.") from exc

        created_at = datetime.now(timezone.utc).isoformat()
        info = {
            "job_id": normalized_id,
            "index_status": "ready",
            "embedding_model": MODEL_NAME,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "total_vectors": int(vectors.shape[0]),
            "similarity_metric": "cosine",
            "created_at": created_at,
        }

        directory = vector_index_directory(normalized_id)
        info_path = directory / "index_info.json"
        directory.mkdir(parents=True, exist_ok=True)
        info_path.unlink(missing_ok=True)
        try:
            _write_json(directory / "vector_metadata.json", vector_metadata)
            _write_index(directory / "index.faiss", index)
            _write_json(info_path, info)
        except (OSError, RuntimeError, ValueError) as exc:
            raise VectorIndexError("Could not persist the FAISS index files.") from exc

        logger.info(
            "Created FAISS index for job %s with %s vectors",
            normalized_id,
            info["total_vectors"],
        )
        return info


def search_vector_index_by_embedding(
    job_id: str,
    query_embedding: np.ndarray,
    *,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    normalized_id = normalize_identifier(job_id)
    if normalized_id is None:
        raise ValueError("Invalid job identifier.")
    if not 1 <= top_k <= 50:
        raise ValueError("top_k must be between 1 and 50.")

    query_vector = np.asarray(query_embedding, dtype=np.float32)
    if query_vector.shape != (1, EMBEDDING_DIMENSION):
        raise EmbeddingModelError("Question embedding has an unexpected dimension.")
    if not np.isfinite(query_vector).all():
        raise EmbeddingModelError("Question embedding contains non-finite values.")
    norm = np.linalg.norm(query_vector, axis=1, keepdims=True)
    if np.any(norm <= 1e-12):
        raise EmbeddingModelError("Question embedding is invalid.")
    query_vector = np.ascontiguousarray(query_vector / norm, dtype=np.float32)

    with _index_lock:
        index, vector_metadata, _ = _load_index_bundle(normalized_id)

    count = min(top_k, index.ntotal)
    try:
        scores, positions = index.search(query_vector, count)
    except RuntimeError as exc:
        raise IndexCorruptError("FAISS could not search the stored vector index.") from exc
    results: list[dict[str, Any]] = []
    for score, position in zip(scores[0], positions[0]):
        if position < 0:
            continue
        if position >= len(vector_metadata):
            raise IndexCorruptError("Search result position has no matching chunk metadata.")
        metadata = vector_metadata[int(position)]
        results.append(
            {
                "chunk_id": metadata["chunk_id"],
                "page_title": metadata["page_title"],
                "page_url": metadata["page_url"],
                "chunk_text": metadata["chunk_text"],
                "similarity_score": float(score),
                "chunk_index": metadata["chunk_index"],
            }
        )
    return results


def search_vector_index(
    job_id: str,
    question: str,
    *,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")
    query_embedding = encode_texts([question.strip()])
    return search_vector_index_by_embedding(
        job_id,
        query_embedding,
        top_k=top_k,
    )
