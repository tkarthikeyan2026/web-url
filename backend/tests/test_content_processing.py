import re
import uuid

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.services import content_processing
from app.services.embeddings import (
    EMBEDDING_DIMENSION,
    EmbeddingModelError,
    EmbeddingRuntime,
    MODEL_NAME,
)
from app.services.processing_storage import (
    load_chunks,
    load_embeddings,
    load_processing_metadata,
)
from app.services.storage import save_job

client = TestClient(app)


class SimpleTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


class TrackingModel:
    def __init__(self) -> None:
        self.encoded_texts: list[str] = []
        self.batch_sizes: list[int] = []

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        self.encoded_texts.extend(texts)
        self.batch_sizes.append(int(kwargs["batch_size"]))
        vectors = np.zeros((len(texts), EMBEDDING_DIMENSION), dtype=np.float32)
        for index in range(len(texts)):
            vectors[index, 0] = index + 3
            vectors[index, 1] = 4
        return vectors


def make_crawl_job(job_id: str, *, status: str = "completed") -> dict:
    page_id = uuid.uuid4().hex
    return {
        "job_id": job_id,
        "website_url": "https://example.com/",
        "status": status,
        "pages": [
            {
                "page_id": page_id,
                "url": "https://example.com/guide",
                "title": "Guide",
                "headings": ["Installation"],
                "text": "Installation\n"
                + " ".join(
                    f"Sentence {index} contains useful words."
                    for index in range(12)
                ),
                "extracted_at": "2026-01-01T00:00:00+00:00",
                "status": "processed",
            },
            {
                "page_id": uuid.uuid4().hex,
                "url": "https://example.com/empty",
                "title": "Empty page",
                "headings": [],
                "text": " \n ",
                "extracted_at": "2026-01-01T00:00:00+00:00",
                "status": "empty",
            },
        ],
    }


def test_process_api_persists_aligned_chunks_and_embeddings(
    monkeypatch,
    tmp_path,
) -> None:
    website_data = tmp_path / "websites"
    processed_data = tmp_path / "processed"
    monkeypatch.setenv("WEBMIND_DATA_DIR", str(website_data))
    monkeypatch.setenv("WEBMIND_PROCESSED_DATA_DIR", str(processed_data))
    monkeypatch.setenv("WEBMIND_CHUNK_SIZE", "40")
    monkeypatch.setenv("WEBMIND_CHUNK_OVERLAP", "8")
    monkeypatch.setenv("WEBMIND_EMBEDDING_BATCH_SIZE", "4")

    job_id = uuid.uuid4().hex
    save_job(make_crawl_job(job_id))
    model = TrackingModel()
    runtime = EmbeddingRuntime(model=model, tokenizer=SimpleTokenizer())
    monkeypatch.setattr(
        content_processing,
        "get_embedding_runtime",
        lambda: runtime,
    )

    started = client.post(f"/api/process/{job_id}")

    assert started.status_code == 202
    assert started.json()["processing_status"] == "queued"

    status_result = client.get(f"/api/process/status/{job_id}")
    assert status_result.status_code == 200
    status_body = status_result.json()
    assert status_body["processing_status"] == "completed_with_errors"
    assert status_body["total_pages"] == 2
    assert status_body["processed_pages"] == 1
    assert status_body["total_chunks"] > 1
    assert status_body["embedding_dimension"] == 384
    assert status_body["model_name"] == MODEL_NAME
    assert len(status_body["processing_errors"]) == 1

    chunks = load_chunks(job_id)
    vectors = load_embeddings(job_id)
    metadata = load_processing_metadata(job_id)
    assert chunks is not None
    assert vectors is not None
    assert [chunk["chunk_id"] for chunk in chunks] == metadata["embedding_chunk_ids"]
    assert model.encoded_texts == [chunk["chunk_text"] for chunk in chunks]
    assert model.batch_sizes == [4]
    assert vectors.shape == (len(chunks), 384)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0)
    for row_index, vector in enumerate(vectors):
        expected = np.array([row_index + 3, 4], dtype=np.float32)
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(vector[:2], expected)

    chunks_response = client.get(f"/api/process/chunks/{job_id}")
    assert chunks_response.status_code == 200
    assert chunks_response.json()["chunks"] == chunks

    repeated = client.post(f"/api/process/{job_id}")
    assert repeated.status_code == 200
    assert repeated.json()["processing_status"] == "completed_with_errors"
    assert model.encoded_texts == [chunk["chunk_text"] for chunk in chunks]


def test_processing_api_rejects_invalid_and_incomplete_jobs(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("WEBMIND_DATA_DIR", str(tmp_path / "websites"))
    monkeypatch.setenv("WEBMIND_PROCESSED_DATA_DIR", str(tmp_path / "processed"))

    assert client.post("/api/process/not-a-uuid").status_code == 404
    assert client.get("/api/process/status/not-a-uuid").status_code == 404
    assert client.get("/api/process/chunks/not-a-uuid").status_code == 404

    job_id = uuid.uuid4().hex
    save_job(make_crawl_job(job_id, status="running"))
    response = client.post(f"/api/process/{job_id}")

    assert response.status_code == 409


def test_processing_status_before_start_is_not_started(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("WEBMIND_DATA_DIR", str(tmp_path / "websites"))
    monkeypatch.setenv("WEBMIND_PROCESSED_DATA_DIR", str(tmp_path / "processed"))
    job_id = uuid.uuid4().hex
    save_job(make_crawl_job(job_id))

    status_result = client.get(f"/api/process/status/{job_id}")
    chunks_result = client.get(f"/api/process/chunks/{job_id}")

    assert status_result.status_code == 200
    assert status_result.json()["processing_status"] == "not_started"
    assert status_result.json()["total_pages"] == 2
    assert chunks_result.json()["chunks"] == []


def test_model_loading_failure_is_reported_in_processing_status(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("WEBMIND_DATA_DIR", str(tmp_path / "websites"))
    monkeypatch.setenv("WEBMIND_PROCESSED_DATA_DIR", str(tmp_path / "processed"))
    job_id = uuid.uuid4().hex
    save_job(make_crawl_job(job_id))

    def fail_model_load() -> EmbeddingRuntime:
        raise EmbeddingModelError("Model download is unavailable.")

    monkeypatch.setattr(content_processing, "get_embedding_runtime", fail_model_load)

    started = client.post(f"/api/process/{job_id}")
    status_result = client.get(f"/api/process/status/{job_id}").json()

    assert started.status_code == 202
    assert status_result["processing_status"] == "failed"
    assert any(
        "Model download is unavailable." in error["error"]
        for error in status_result["processing_errors"]
    )


def test_empty_pages_complete_with_errors_without_loading_model(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("WEBMIND_DATA_DIR", str(tmp_path / "websites"))
    monkeypatch.setenv("WEBMIND_PROCESSED_DATA_DIR", str(tmp_path / "processed"))

    job_id = uuid.uuid4().hex
    job = make_crawl_job(job_id)
    job["pages"] = [job["pages"][1]]
    save_job(job)

    def unexpected_model_load() -> EmbeddingRuntime:
        raise AssertionError("The model should not load when there is no text.")

    monkeypatch.setattr(
        content_processing,
        "get_embedding_runtime",
        unexpected_model_load,
    )

    started = client.post(f"/api/process/{job_id}")
    status_result = client.get(f"/api/process/status/{job_id}").json()
    vectors = load_embeddings(job_id)

    assert started.status_code == 202
    assert status_result["processing_status"] == "completed_with_errors"
    assert status_result["total_chunks"] == 0
    assert status_result["embedding_dimension"] == 384
    assert status_result["processing_errors"]
    assert vectors is not None
    assert vectors.shape == (0, 384)
