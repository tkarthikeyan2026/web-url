import os
import uuid

import faiss
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import vector_index
from app.services.embeddings import EMBEDDING_DIMENSION, MODEL_NAME, encode_texts
from app.services.processing_storage import (
    save_chunks,
    save_embeddings,
    save_processing_metadata,
)
from app.services.storage import save_job

client = TestClient(app)


def install_processed_job(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    *,
    vectors: np.ndarray | None = None,
    chunk_count: int = 2,
) -> tuple[str, list[dict[str, object]]]:
    job_id = uuid.uuid4().hex
    monkeypatch.setenv("WEBMIND_DATA_DIR", str(tmp_path / "websites"))
    monkeypatch.setenv("WEBMIND_PROCESSED_DATA_DIR", str(tmp_path / "processed"))
    monkeypatch.setenv("WEBMIND_VECTOR_INDEX_DIR", str(tmp_path / "indexes"))
    save_job(
        {
            "job_id": job_id,
            "website_url": "https://example.test/",
            "status": "completed",
            "pages": [],
        }
    )
    chunks = [
        {
            "chunk_id": f"chunk-{index}",
            "job_id": job_id,
            "page_id": f"page-{index}",
            "page_url": f"https://example.test/page-{index}",
            "page_title": f"Page {index}",
            "chunk_index": index,
            "chunk_text": f"Extracted content for page {index}.",
            "token_count": 6,
        }
        for index in range(chunk_count)
    ]
    matrix = vectors
    if matrix is None:
        matrix = np.zeros((chunk_count, EMBEDDING_DIMENSION), dtype=np.float32)
        if chunk_count > 0:
            matrix[0, 0] = 3
        if chunk_count > 1:
            matrix[1, 1] = 4
    save_chunks(job_id, chunks)
    save_embeddings(job_id, matrix)
    save_processing_metadata(
        job_id,
        {
            "job_id": job_id,
            "processing_status": "completed",
            "total_chunks": chunk_count,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "model_name": MODEL_NAME,
            "embedding_chunk_ids": [chunk["chunk_id"] for chunk in chunks],
        },
    )
    return job_id, chunks


def test_faiss_index_creation_persists_normalized_vectors_and_mapping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    job_id, chunks = install_processed_job(monkeypatch, tmp_path)

    info = vector_index.create_vector_index(job_id)
    directory = vector_index.vector_index_directory(job_id)
    index = faiss.read_index(str(directory / "index.faiss"))

    assert info["index_status"] == "ready"
    assert info["job_id"] == job_id
    assert info["total_vectors"] == 2
    assert info["embedding_dimension"] == 384
    assert info["embedding_model"] == MODEL_NAME
    assert info["similarity_metric"] == "cosine"
    assert (directory / "vector_metadata.json").is_file()
    assert index.d == EMBEDDING_DIMENSION
    assert index.ntotal == len(chunks)
    assert index.metric_type == faiss.METRIC_INNER_PRODUCT
    np.testing.assert_allclose(index.reconstruct(0)[:2], [1.0, 0.0])
    np.testing.assert_allclose(index.reconstruct(1)[:2], [0.0, 1.0])

    status = vector_index.get_vector_index_status(job_id)
    assert status["index_status"] == "ready"
    assert status["created_at"] == info["created_at"]


def test_repeated_index_creation_reuses_existing_index(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    job_id, _ = install_processed_job(monkeypatch, tmp_path)

    first = vector_index.create_vector_index(job_id)
    second = vector_index.create_vector_index(job_id)

    assert second == first


@pytest.mark.parametrize(
    ("vectors", "chunk_count", "message"),
    [
        (np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32), 0, "no embeddings"),
        (np.zeros((2, 8), dtype=np.float32), 2, "384 dimensions"),
        (np.zeros((1, EMBEDDING_DIMENSION), dtype=np.float32), 2, "count"),
        (np.zeros((2, EMBEDDING_DIMENSION), dtype=np.float32), 2, "empty vector"),
        (
            np.full((2, EMBEDDING_DIMENSION), np.nan, dtype=np.float32),
            2,
            "non-finite",
        ),
    ],
)
def test_invalid_embedding_data_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    vectors: np.ndarray,
    chunk_count: int,
    message: str,
) -> None:
    job_id, _ = install_processed_job(
        monkeypatch,
        tmp_path,
        vectors=vectors,
        chunk_count=chunk_count,
    )

    with pytest.raises(vector_index.IndexInputError, match=message):
        vector_index.create_vector_index(job_id)


def test_search_returns_top_k_chunks_with_aligned_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    job_id, _ = install_processed_job(monkeypatch, tmp_path)
    vector_index.create_vector_index(job_id)
    query = np.zeros((1, EMBEDDING_DIMENSION), dtype=np.float32)
    query[0, 0] = 0.6
    query[0, 1] = 0.8
    monkeypatch.setattr(vector_index, "encode_texts", lambda texts: query)

    results = vector_index.search_vector_index(job_id, "Which page?", top_k=1)

    assert len(results) == 1
    assert results[0] == {
        "chunk_id": "chunk-1",
        "page_title": "Page 1",
        "page_url": "https://example.test/page-1",
        "chunk_text": "Extracted content for page 1.",
        "similarity_score": pytest.approx(0.8),
        "chunk_index": 1,
    }


def test_indexes_are_isolated_per_job(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    first_job, _ = install_processed_job(monkeypatch, tmp_path)
    second_job = uuid.uuid4().hex
    save_job(
        {
            "job_id": second_job,
            "website_url": "https://another.test/",
            "status": "completed",
            "pages": [],
        }
    )
    second_chunks = [
        {
            "chunk_id": "second-chunk",
            "job_id": second_job,
            "page_id": "second-page",
            "page_url": "https://another.test/about",
            "page_title": "Another site",
            "chunk_index": 0,
            "chunk_text": "Content for the second website.",
        }
    ]
    second_vectors = np.zeros((1, EMBEDDING_DIMENSION), dtype=np.float32)
    second_vectors[0, 0] = 1
    save_chunks(second_job, second_chunks)
    save_embeddings(second_job, second_vectors)
    save_processing_metadata(
        second_job,
        {
            "job_id": second_job,
            "processing_status": "completed",
            "total_chunks": 1,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "model_name": MODEL_NAME,
            "embedding_chunk_ids": ["second-chunk"],
        },
    )

    first_info = vector_index.create_vector_index(first_job)
    second_info = vector_index.create_vector_index(second_job)

    assert first_info["total_vectors"] == 2
    assert second_info["total_vectors"] == 1
    assert first_info["job_id"] != second_info["job_id"]
    assert vector_index.vector_index_directory(first_job) != vector_index.vector_index_directory(
        second_job
    )


def test_index_and_search_api_validate_jobs_and_responses(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    job_id, _ = install_processed_job(monkeypatch, tmp_path)
    not_created = client.get(f"/api/index/status/{job_id}")
    assert not_created.status_code == 200
    assert not_created.json()["index_status"] == "not_created"
    assert not_created.json()["total_vectors"] == 0

    assert client.post("/api/index/not-a-uuid").status_code == 404
    assert client.get("/api/index/status/not-a-uuid").status_code == 404
    assert client.post("/api/search/not-a-uuid", json={"question": "test"}).status_code == 404
    assert client.post(
        f"/api/search/{job_id}",
        json={"question": "   "},
    ).status_code == 422
    assert client.post(
        f"/api/search/{job_id}",
        json={"question": "test", "top_k": 0},
    ).status_code == 422

    created = client.post(f"/api/index/{job_id}")
    assert created.status_code == 200
    assert created.json()["index_status"] == "ready"

    query = np.zeros((1, EMBEDDING_DIMENSION), dtype=np.float32)
    query[0, 0] = 1
    monkeypatch.setattr(vector_index, "encode_texts", lambda texts: query)
    response = client.post(
        f"/api/search/{job_id}",
        json={"question": "Find page one", "top_k": 1},
    )

    assert response.status_code == 200
    assert response.json()["question"] == "Find page one"
    assert response.json()["num_results"] == 1
    assert response.json()["results"][0]["chunk_id"] == "chunk-0"


def test_index_api_requires_completed_processed_content(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    job_id = uuid.uuid4().hex
    monkeypatch.setenv("WEBMIND_DATA_DIR", str(tmp_path / "websites"))
    monkeypatch.setenv("WEBMIND_PROCESSED_DATA_DIR", str(tmp_path / "processed"))
    monkeypatch.setenv("WEBMIND_VECTOR_INDEX_DIR", str(tmp_path / "indexes"))
    save_job(
        {
            "job_id": job_id,
            "website_url": "https://example.test/",
            "status": "completed",
            "pages": [],
        }
    )

    response = client.post(f"/api/index/{job_id}")

    assert response.status_code == 409
    assert "not been processed" in response.json()["detail"]


def test_search_does_not_hide_missing_or_corrupted_indexes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    job_id, _ = install_processed_job(monkeypatch, tmp_path)

    missing_response = client.post(
        f"/api/search/{job_id}",
        json={"question": "Find something"},
    )
    assert missing_response.status_code == 409

    directory = vector_index.vector_index_directory(job_id)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "index.faiss").write_bytes(b"not a FAISS index")
    (directory / "vector_metadata.json").write_text("[]", encoding="utf-8")
    (directory / "index_info.json").write_text("{}", encoding="utf-8")
    assert vector_index.get_vector_index_status(job_id)["index_status"] == "corrupted"

    corrupted_response = client.post(
        f"/api/search/{job_id}",
        json={"question": "Find something"},
    )
    assert corrupted_response.status_code == 500


@pytest.mark.skipif(
    os.getenv("WEBMIND_RUN_REAL_MODEL_TESTS") != "1",
    reason="Set WEBMIND_RUN_REAL_MODEL_TESTS=1 to run real model search integration.",
)
def test_real_model_embeddings_search_through_faiss(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    job_id, chunks = install_processed_job(monkeypatch, tmp_path)
    chunks[0]["chunk_text"] = "The company offers web hosting and cloud server services."
    chunks[1]["chunk_text"] = "The restaurant serves fresh pizza, pasta, and salads."
    save_chunks(job_id, chunks)
    save_embeddings(
        job_id,
        encode_texts([str(chunk["chunk_text"]) for chunk in chunks]),
    )

    vector_index.create_vector_index(job_id)
    results = vector_index.search_vector_index(
        job_id,
        "Which web hosting and cloud server services does the company offer?",
        top_k=1,
    )

    assert results[0]["chunk_id"] == "chunk-0"
