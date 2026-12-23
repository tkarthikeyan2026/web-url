import logging
import threading
from datetime import datetime, timezone
from typing import Any

import numpy as np

from app.services.embeddings import (
    EMBEDDING_DIMENSION,
    MODEL_NAME,
    EmbeddingModelError,
    EmbeddingRuntime,
    encode_texts,
    get_embedding_runtime,
)
from app.services.processing_storage import (
    clear_processed_artifacts,
    load_processing_metadata,
    save_chunks,
    save_embeddings,
    save_processing_metadata,
)
from app.services.storage import load_job, normalize_identifier
from app.services.text_processing import chunk_page_text, clean_text

logger = logging.getLogger(__name__)
_active_jobs: set[str] = set()
_active_jobs_lock = threading.Lock()
_inference_lock = threading.Lock()


class ContentProcessingError(RuntimeError):
    pass


def processing_settings() -> tuple[int, int, int]:
    import os

    try:
        chunk_size = int(os.getenv("WEBMIND_CHUNK_SIZE", "500"))
        overlap = int(os.getenv("WEBMIND_CHUNK_OVERLAP", "75"))
        batch_size = int(os.getenv("WEBMIND_EMBEDDING_BATCH_SIZE", "32"))
    except ValueError as exc:
        raise ValueError("Chunking and embedding settings must be integers.") from exc

    if not 1 <= chunk_size <= 510:
        raise ValueError("WEBMIND_CHUNK_SIZE must be between 1 and 510.")
    if not 0 <= overlap < chunk_size:
        raise ValueError(
            "WEBMIND_CHUNK_OVERLAP must be non-negative and smaller than chunk size."
        )
    if not 1 <= batch_size <= 256:
        raise ValueError("WEBMIND_EMBEDDING_BATCH_SIZE must be between 1 and 256.")
    return chunk_size, overlap, batch_size


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_metadata(job_id: str, pages: list[Any]) -> dict[str, Any]:
    now = _now()
    return {
        "job_id": job_id,
        "processing_status": "queued",
        "total_pages": len(pages),
        "processed_pages": 0,
        "total_chunks": 0,
        "embedding_dimension": 0,
        "model_name": MODEL_NAME,
        "processing_errors": [],
        "embedding_chunk_ids": [],
        "source_pages": [],
        "created_at": now,
        "updated_at": now,
    }


def queue_content_processing(job_id: str, crawl_job: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    normalized_id = normalize_identifier(job_id)
    if normalized_id is None:
        raise ValueError("Invalid job identifier.")

    with _active_jobs_lock:
        existing = load_processing_metadata(normalized_id)
        if existing and existing["processing_status"] in {
            "completed",
            "completed_with_errors",
        }:
            return existing, False
        if normalized_id in _active_jobs:
            return existing or _new_metadata(normalized_id, crawl_job["pages"]), False

        pages = crawl_job.get("pages", [])
        metadata = _new_metadata(normalized_id, pages)
        save_processing_metadata(normalized_id, metadata)
        _active_jobs.add(normalized_id)
        return metadata, True


def _page_content(
    pages: list[Any],
    *,
    job_id: str,
    chunk_size: int,
    overlap: int,
    tokenizer: Any | None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, str]]]:
    chunks: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    source_pages: list[dict[str, str]] = []
    seen_page_ids: set[str] = set()
    seen_page_urls: set[str] = set()

    for page in pages:
        if not isinstance(page, dict):
            errors.append({"page_id": "", "error": "Stored page metadata is invalid."})
            continue

        page_id = str(page.get("page_id", ""))
        page_url = str(page.get("url", ""))
        page_title = str(page.get("title", "Untitled page"))
        if not page_id or not page_url:
            errors.append(
                {"page_id": page_id, "error": "Stored page is missing its ID or URL."}
            )
            continue
        if page_id in seen_page_ids:
            errors.append(
                {"page_id": page_id, "error": "Duplicate page ID was skipped."}
            )
            continue
        if page_url in seen_page_urls:
            errors.append(
                {"page_id": page_id, "error": "Duplicate source page URL was skipped."}
            )
            continue
        seen_page_ids.add(page_id)
        seen_page_urls.add(page_url)

        text = clean_text(page.get("text", ""))
        if not text:
            errors.append(
                {"page_id": page_id, "error": f"No usable text was found in {page_url}."}
            )
            continue

        page_headings = page.get("headings", [])
        if not isinstance(page_headings, list):
            page_headings = []
        page_chunks = chunk_page_text(
            text,
            job_id=job_id,
            page_id=page_id,
            page_url=page_url,
            page_title=page_title,
            headings=[heading for heading in page_headings if isinstance(heading, str)],
            chunk_size=chunk_size,
            overlap=overlap,
            tokenizer=tokenizer,
        )
        if not page_chunks:
            errors.append(
                {"page_id": page_id, "error": f"No chunks were generated for {page_url}."}
            )
            continue

        chunks.extend(page_chunks)
        source_pages.append(
            {
                "page_id": page_id,
                "page_url": page_url,
                "page_title": page_title,
                "extracted_at": str(page.get("extracted_at", "")),
                "status": str(page.get("status", "processed")),
            }
        )

    return chunks, errors, source_pages


def _build_chunks(
    job_id: str,
    pages: list[Any],
    chunk_size: int,
    overlap: int,
    runtime: EmbeddingRuntime | None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, str]]]:
    return _page_content(
        pages,
        job_id=job_id,
        chunk_size=chunk_size,
        overlap=overlap,
        tokenizer=runtime.tokenizer if runtime else None,
    )


def process_crawl_content(job_id: str) -> dict[str, Any]:
    crawl_job = load_job(job_id)
    if crawl_job is None:
        raise ContentProcessingError("Crawl job was not found.")
    if crawl_job.get("status") not in {"completed", "completed_with_errors"}:
        raise ContentProcessingError("Only completed crawl jobs can be processed.")

    pages = crawl_job.get("pages")
    if not isinstance(pages, list):
        raise ContentProcessingError("Crawl job does not contain a valid pages list.")

    chunk_size, overlap, batch_size = processing_settings()
    metadata = load_processing_metadata(job_id) or _new_metadata(job_id, pages)
    metadata.update(
        {
            "processing_status": "processing",
            "total_pages": len(pages),
            "processed_pages": 0,
            "total_chunks": 0,
            "embedding_dimension": 0,
            "processing_errors": [],
            "embedding_chunk_ids": [],
            "source_pages": [],
            "updated_at": _now(),
        }
    )
    save_processing_metadata(job_id, metadata)
    clear_processed_artifacts(job_id)

    usable_text_exists = any(
        isinstance(page, dict) and clean_text(page.get("text", ""))
        for page in pages
    )
    runtime = get_embedding_runtime() if usable_text_exists else None
    chunks, errors, source_pages = _build_chunks(
        job_id,
        pages,
        chunk_size,
        overlap,
        runtime,
    )
    if not chunks and not errors:
        errors.append(
            {"page_id": "", "error": "No non-empty page content was available to process."}
        )
    save_chunks(job_id, chunks)

    metadata.update(
        {
            "total_chunks": len(chunks),
            "processed_pages": len(source_pages),
            "processing_errors": errors,
            "source_pages": source_pages,
            "embedding_chunk_ids": [chunk["chunk_id"] for chunk in chunks],
            "updated_at": _now(),
        }
    )
    save_processing_metadata(job_id, metadata)

    if chunks:
        if runtime is None:
            raise EmbeddingModelError("Embedding model was unavailable for non-empty text.")
        with _inference_lock:
            vectors = encode_texts(
                [chunk["chunk_text"] for chunk in chunks],
                batch_size=batch_size,
                runtime=runtime,
            )
    else:
        vectors = np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)

    if vectors.shape[0] != len(chunks):
        raise EmbeddingModelError(
            "Embedding count does not match the saved chunk count."
        )
    save_embeddings(job_id, vectors)

    metadata.update(
        {
            "processing_status": (
                "completed_with_errors" if errors else "completed"
            ),
            "embedding_dimension": EMBEDDING_DIMENSION,
            "updated_at": _now(),
        }
    )
    save_processing_metadata(job_id, metadata)
    logger.info(
        "Processed crawl job %s: %s pages, %s chunks, embedding dimension %s",
        job_id,
        metadata["processed_pages"],
        metadata["total_chunks"],
        metadata["embedding_dimension"],
    )
    return metadata


def run_content_processing_job(job_id: str) -> None:
    try:
        process_crawl_content(job_id)
    except ContentProcessingError as exc:
        logger.warning("Content processing failed for job %s: %s", job_id, exc)
        _set_failed(job_id, str(exc))
    except EmbeddingModelError as exc:
        logger.exception("Embedding operation failed for job %s", job_id)
        _set_failed(job_id, str(exc))
    except ValueError as exc:
        logger.error("Invalid processing configuration for job %s: %s", job_id, exc)
        _set_failed(job_id, str(exc))
    except Exception:
        logger.exception("Unexpected content processing failure for job %s", job_id)
        _set_failed(job_id, "Content processing failed unexpectedly. Please retry.")
    finally:
        with _active_jobs_lock:
            _active_jobs.discard(normalize_identifier(job_id) or job_id)


def _set_failed(job_id: str, error: str) -> None:
    metadata = load_processing_metadata(job_id) or _new_metadata(job_id, [])
    metadata.update(
        {
            "processing_status": "failed",
            "processing_errors": [
                *metadata.get("processing_errors", []),
                {"page_id": "", "error": error},
            ],
            "updated_at": _now(),
        }
    )
    save_processing_metadata(job_id, metadata)
