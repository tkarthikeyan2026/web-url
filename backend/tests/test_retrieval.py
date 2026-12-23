import os
import re
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import retrieval
from app.services.context_builder import build_context, deduplicate_passages
from app.services.embeddings import EMBEDDING_DIMENSION, MODEL_NAME, encode_texts
from app.services.processing_storage import (
    save_chunks,
    save_embeddings,
    save_processing_metadata,
)
from app.services.query_processing import (
    MAX_QUESTION_LENGTH,
    EmbeddedQuestion,
    QueryValidationError,
    embed_question,
    prepare_question,
)
from app.services.retrieval_evaluation import evaluate_retrieval
from app.services.storage import save_job
from app.services.vector_index import create_vector_index

client = TestClient(app)


class WhitespaceTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


class FullLengthTokenizer:
    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        verbose: bool = True,
    ) -> list[str]:
        assert verbose is False
        return text.split()


class FakeModel:
    def __init__(self) -> None:
        self.encoded: list[list[str]] = []

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        self.encoded.append(texts)
        vector = np.zeros((len(texts), EMBEDDING_DIMENSION), dtype=np.float32)
        vector[:, 0] = 1
        return vector


def install_index_job(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    *,
    title: str,
    text: str,
    vector_position: int,
    create_index: bool = True,
) -> str:
    job_id = uuid.uuid4().hex
    monkeypatch.setenv("WEBMIND_DATA_DIR", str(tmp_path / "websites"))
    monkeypatch.setenv("WEBMIND_PROCESSED_DATA_DIR", str(tmp_path / "processed"))
    monkeypatch.setenv("WEBMIND_VECTOR_INDEX_DIR", str(tmp_path / "indexes"))
    save_job(
        {
            "job_id": job_id,
            "website_url": f"https://{title.lower().replace(' ', '-')}.test/",
            "status": "completed",
            "pages": [],
        }
    )
    chunks = [
        {
            "chunk_id": f"chunk-{job_id}",
            "job_id": job_id,
            "page_id": f"page-{job_id}",
            "page_url": f"https://{title.lower().replace(' ', '-')}.test/guide",
            "page_title": title,
            "chunk_index": 0,
            "chunk_text": text,
            "token_count": len(text.split()),
        }
    ]
    embeddings = np.zeros((1, EMBEDDING_DIMENSION), dtype=np.float32)
    embeddings[0, vector_position] = 1
    save_chunks(job_id, chunks)
    save_embeddings(job_id, embeddings)
    save_processing_metadata(
        job_id,
        {
            "job_id": job_id,
            "processing_status": "completed",
            "total_chunks": 1,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "model_name": MODEL_NAME,
            "embedding_chunk_ids": [chunks[0]["chunk_id"]],
        },
    )
    if create_index:
        create_vector_index(job_id)
    return job_id


def mock_question_embedding(
    monkeypatch: pytest.MonkeyPatch,
    vector_position: int = 0,
) -> None:
    vector = np.zeros((1, EMBEDDING_DIMENSION), dtype=np.float32)
    vector[0, vector_position] = 1

    def embed(prepared):
        return EmbeddedQuestion(prepared, vector, WhitespaceTokenizer())

    monkeypatch.setattr(retrieval, "embed_question", embed)


def test_query_validation_cleans_whitespace_and_preserves_original() -> None:
    question = "  Where   are the services?\n"

    prepared = prepare_question(question)

    assert prepared.original_question == question
    assert prepared.normalized_question == "Where are the services?"
    with pytest.raises(QueryValidationError, match="empty"):
        prepare_question(" \n ")
    with pytest.raises(QueryValidationError, match="2000"):
        prepare_question("q" * (MAX_QUESTION_LENGTH + 1))


def test_question_embedding_uses_normalized_text_and_existing_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeModel()
    runtime = type("Runtime", (), {"model": model, "tokenizer": WhitespaceTokenizer()})()
    monkeypatch.setattr("app.services.query_processing.get_embedding_runtime", lambda: runtime)
    prepared = prepare_question("  How   can I contact support? ")

    embedded = embed_question(prepared)

    assert model.encoded == [["How can I contact support?"]]
    assert embedded.prepared.original_question == "  How   can I contact support? "
    assert embedded.embedding.shape == (1, EMBEDDING_DIMENSION)
    assert embedded.tokenizer is runtime.tokenizer


def test_retrieval_filters_scores_deduplicates_and_preserves_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WEBMIND_RETRIEVAL_MIN_SIMILARITY", "0.30")
    monkeypatch.setenv("WEBMIND_RETRIEVAL_MAX_PASSAGES", "10")
    monkeypatch.setenv("WEBMIND_RETRIEVAL_CONTEXT_MAX_TOKENS", "1000")
    question = prepare_question("  What   services? ")
    mock_question_embedding(monkeypatch)
    monkeypatch.setattr(
        retrieval,
        "get_vector_index_status",
        lambda job_id: {
            "job_id": job_id,
            "index_status": "ready",
            "embedding_model": MODEL_NAME,
            "embedding_dimension": EMBEDDING_DIMENSION,
        },
    )
    candidates = [
        {
            "chunk_id": "hosting",
            "page_title": "Cloud services",
            "page_url": "https://example.test/services",
            "chunk_text": "The company provides cloud hosting and managed databases.",
            "chunk_index": 0,
            "similarity_score": 0.82,
        },
        {
            "chunk_id": "hosting-duplicate",
            "page_title": "Cloud services copy",
            "page_url": "https://example.test/services-copy",
            "chunk_text": "The company provides cloud hosting and managed databases.",
            "chunk_index": 0,
            "similarity_score": 0.79,
        },
        {
            "chunk_id": "security",
            "page_title": "Security",
            "page_url": "https://example.test/security",
            "chunk_text": "Security reviews are available for small businesses.",
            "chunk_index": 0,
            "similarity_score": 0.51,
        },
        {
            "chunk_id": "unrelated",
            "page_title": "Weather",
            "page_url": "https://example.test/weather",
            "chunk_text": "The weather is sunny today.",
            "chunk_index": 0,
            "similarity_score": 0.29,
        },
    ]
    monkeypatch.setattr(
        retrieval,
        "search_vector_index_by_embedding",
        lambda job_id, embedding, top_k: candidates,
    )

    result = retrieval.retrieve_information("a" * 32, question.original_question, top_k=5)

    assert result["question"] == question.original_question
    assert result["retrieval_status"] == "sufficient_context"
    assert result["insufficient_context"] is False
    assert result["retrieved_passage_count"] == 2
    assert [item["chunk_id"] for item in result["retrieved_passages"]] == [
        "hosting",
        "security",
    ]
    assert result["similarity_scores"] == [0.82, 0.51]
    assert result["source_urls"] == [
        "https://example.test/services",
        "https://example.test/security",
    ]
    assert result["context"]["question"] == question.original_question
    assert result["context"]["context_text"].count("The company provides") == 1
    assert result["context"]["sources"][0] == {
        "title": "Cloud services",
        "url": "https://example.test/services",
    }


def test_similarity_threshold_marks_unrelated_question_insufficient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WEBMIND_RETRIEVAL_MIN_SIMILARITY", "0.30")
    mock_question_embedding(monkeypatch)
    monkeypatch.setattr(
        retrieval,
        "get_vector_index_status",
        lambda job_id: {
            "job_id": job_id,
            "index_status": "ready",
            "embedding_model": MODEL_NAME,
            "embedding_dimension": EMBEDDING_DIMENSION,
        },
    )
    monkeypatch.setattr(
        retrieval,
        "search_vector_index_by_embedding",
        lambda job_id, embedding, top_k: [
            {
                "chunk_id": "weak",
                "page_title": "Services",
                "page_url": "https://example.test/services",
                "chunk_text": "We offer several services.",
                "chunk_index": 0,
                "similarity_score": 0.29,
            }
        ],
    )

    result = retrieval.retrieve_information("b" * 32, "How many moons does Jupiter have?")

    assert result["retrieval_status"] == "insufficient_context"
    assert result["insufficient_context"] is True
    assert result["retrieved_passages"] == []


def test_context_builder_deduplicates_sources_and_never_truncates_passages() -> None:
    tokenizer = WhitespaceTokenizer()
    long_passage = {
        "chunk_id": "long",
        "page_title": "Long source",
        "page_url": "https://example.test/long",
        "chunk_text": "important " * 80,
        "chunk_index": 0,
        "similarity_score": 0.9,
    }
    short_passage = {
        "chunk_id": "short",
        "page_title": "Short source",
        "page_url": "https://example.test/short",
        "chunk_text": "Whole short passage.",
        "chunk_index": 1,
        "similarity_score": 0.8,
    }
    single_short_context = build_context(
        job_id="job",
        question="Question",
        passages=[short_passage],
        max_tokens=100,
        tokenizer=tokenizer,
    )

    context = build_context(
        job_id="job",
        question="Question",
        passages=[long_passage, short_passage, short_passage],
        max_tokens=single_short_context["context_token_count"],
        tokenizer=tokenizer,
    )

    assert [item["chunk_id"] for item in context["context"]] == ["short"]
    assert context["context"][0]["chunk_text"] == "Whole short passage."
    assert context["context_token_count"] <= single_short_context["context_token_count"]
    assert context["sources"] == [
        {"title": "Short source", "url": "https://example.test/short"}
    ]


def test_context_builder_counts_full_context_beyond_tokenizer_limit_without_truncating() -> None:
    passage = {
        "chunk_id": "long-context",
        "page_title": "Long source",
        "page_url": "https://example.test/long",
        "chunk_text": "evidence " * 700,
        "chunk_index": 0,
        "similarity_score": 0.9,
    }

    context = build_context(
        job_id="job",
        question="Question",
        passages=[passage],
        max_tokens=1000,
        tokenizer=FullLengthTokenizer(),
    )

    assert len(context["context"]) == 1
    assert context["context"][0]["chunk_text"] == passage["chunk_text"]
    assert context["context_token_count"] > 512


def test_highly_overlapping_passages_are_deduplicated() -> None:
    base_text = " ".join(f"term{index}" for index in range(30))
    near_duplicate = " ".join(f"term{index}" for index in range(29))
    passages = [
        {
            "chunk_id": "first",
            "page_url": "https://example.test/page",
            "chunk_text": base_text,
        },
        {
            "chunk_id": "near-duplicate",
            "page_url": "https://example.test/page",
            "chunk_text": near_duplicate,
        },
        {
            "chunk_id": "same-text-other-page",
            "page_url": "https://example.test/other",
            "chunk_text": base_text,
        },
    ]

    unique = deduplicate_passages(passages)

    assert [item["chunk_id"] for item in unique] == ["first"]


def test_retrieval_keeps_website_indexes_isolated(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    first_job = install_index_job(
        monkeypatch,
        tmp_path,
        title="First Site",
        text="First site cloud hosting information.",
        vector_position=0,
    )
    second_job = install_index_job(
        monkeypatch,
        tmp_path,
        title="Second Site",
        text="Second site gardening information.",
        vector_position=1,
    )
    monkeypatch.setenv("WEBMIND_RETRIEVAL_MIN_SIMILARITY", "0.30")
    mock_question_embedding(monkeypatch, vector_position=0)

    first_result = retrieval.retrieve_information(first_job, "Tell me about hosting.")
    second_result = retrieval.retrieve_information(second_job, "Tell me about hosting.")

    assert [item["chunk_id"] for item in first_result["retrieved_passages"]] == [
        f"chunk-{first_job}"
    ]
    assert second_result["retrieval_status"] == "insufficient_context"
    assert second_result["retrieved_passages"] == []


def test_retrieval_status_and_api_error_responses(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    job_id = uuid.uuid4().hex
    monkeypatch.setenv("WEBMIND_DATA_DIR", str(tmp_path / "websites"))
    monkeypatch.setenv("WEBMIND_VECTOR_INDEX_DIR", str(tmp_path / "indexes"))
    save_job(
        {
            "job_id": job_id,
            "website_url": "https://example.test/",
            "status": "completed",
            "pages": [],
        }
    )

    status_response = client.get(f"/api/retrieve/status/{job_id}")
    assert status_response.status_code == 200
    assert status_response.json()["index_available"] is False
    assert status_response.json()["embedding_model"] == MODEL_NAME
    assert status_response.json()["retrieval_configuration"]["default_top_k"] == 5

    missing_index = client.post(
        f"/api/retrieve/{job_id}",
        json={"question": "Tell me about the site."},
    )
    assert missing_index.status_code == 409
    assert client.post(
        "/api/retrieve/not-a-uuid",
        json={"question": "A valid question"},
    ).status_code == 404
    assert client.post(
        f"/api/retrieve/{job_id}",
        json={"question": "  "},
    ).status_code == 422
    assert client.post(
        f"/api/retrieve/{job_id}",
        json={"question": "x" * (MAX_QUESTION_LENGTH + 1)},
    ).status_code == 422
    assert client.post(
        f"/api/retrieve/{job_id}",
        json={"question": "valid question", "top_k": 11},
    ).status_code == 422


def test_retrieval_api_returns_structured_context_without_an_answer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    job_id = install_index_job(
        monkeypatch,
        tmp_path,
        title="Support",
        text="Contact the support team by email for account assistance.",
        vector_position=0,
    )
    mock_question_embedding(monkeypatch)

    response = client.post(
        f"/api/retrieve/{job_id}",
        json={"question": "  How do I contact support?  ", "top_k": 5},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["question"] == "  How do I contact support?  "
    assert result["job_id"] == job_id
    assert result["retrieval_status"] == "sufficient_context"
    assert result["retrieved_passage_count"] == 1
    assert result["retrieved_passages"][0]["page_title"] == "Support"
    assert result["context"]["context"][0]["chunk_text"] == (
        "Contact the support team by email for account assistance."
    )
    assert "answer" not in result


def test_retrieval_evaluation_reports_labeled_metrics_only() -> None:
    retrieval_results = {
        "first question": [
            {"chunk_id": "a", "page_url": "https://example.test/a"},
        ],
        "second question": [
            {"chunk_id": "unrelated", "page_url": "https://example.test/x"},
            {"chunk_id": "b", "page_url": "https://example.test/b"},
        ],
        "unrelated question": [],
        "unlabeled question": [
            {"chunk_id": "unlabeled", "page_url": "https://example.test/u"},
        ],
    }
    metrics = evaluate_retrieval(
        [
            {
                "question": "first question",
                "relevant_chunk_ids": {"a"},
                "expected_source_urls": {"https://example.test/a"},
            },
            {
                "question": "second question",
                "relevant_chunk_ids": {"b"},
                "expected_source_urls": {"https://example.test/b"},
            },
            {"question": "unrelated question", "expects_no_results": True},
            {"question": "unlabeled question"},
        ],
        lambda question: retrieval_results[question],
        k=2,
    )

    assert metrics == {
        "k": 2,
        "total_queries": 4,
        "relevance_labeled_queries": 2,
        "recall_at_k": 1.0,
        "precision_at_k": 0.5,
        "mean_reciprocal_rank": 0.75,
        "source_attribution_correctness": 1.0,
        "unrelated_questions": 1,
        "unrelated_false_positive_rate": 0.0,
    }


def test_unlabeled_evaluation_does_not_claim_relevance_scores() -> None:
    metrics = evaluate_retrieval(
        [{"question": "unlabeled"}],
        lambda question: [{"chunk_id": "result"}],
    )

    assert metrics["recall_at_k"] is None
    assert metrics["precision_at_k"] is None
    assert metrics["mean_reciprocal_rank"] is None
    assert metrics["source_attribution_correctness"] is None


@pytest.mark.skipif(
    os.getenv("WEBMIND_RUN_REAL_MODEL_TESTS") != "1",
    reason="Set WEBMIND_RUN_REAL_MODEL_TESTS=1 for the real-model retrieval evaluation.",
)
def test_real_model_relevance_threshold_separates_controlled_questions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    job_id = install_index_job(
        monkeypatch,
        tmp_path,
        title="Cloud services",
        text="The company provides cloud hosting, managed databases, and cybersecurity consulting.",
        vector_position=0,
        create_index=False,
    )
    additional_chunks = [
        {
            "chunk_id": "location",
            "job_id": job_id,
            "page_id": "location-page",
            "page_url": "https://cloud-services.test/location",
            "page_title": "Location",
            "chunk_index": 0,
            "chunk_text": "We are located in Portland and open Tuesday through Sunday.",
            "token_count": 12,
        },
        {
            "chunk_id": "menu",
            "job_id": job_id,
            "page_id": "menu-page",
            "page_url": "https://cloud-services.test/menu",
            "page_title": "Menu",
            "chunk_index": 0,
            "chunk_text": "Our restaurant menu features pizza, pasta, and fresh salads.",
            "token_count": 10,
        },
    ]
    first_chunk = {
        "chunk_id": f"chunk-{job_id}",
        "job_id": job_id,
        "page_id": f"page-{job_id}",
        "page_url": "https://cloud-services.test/services",
        "page_title": "Cloud services",
        "chunk_index": 0,
        "chunk_text": "The company provides cloud hosting, managed databases, and cybersecurity consulting.",
        "token_count": 12,
    }
    chunks = [first_chunk, *additional_chunks]
    vectors = encode_texts([chunk["chunk_text"] for chunk in chunks])
    save_chunks(job_id, chunks)
    save_embeddings(job_id, vectors)
    save_processing_metadata(
        job_id,
        {
            "job_id": job_id,
            "processing_status": "completed",
            "total_chunks": len(chunks),
            "embedding_dimension": EMBEDDING_DIMENSION,
            "model_name": MODEL_NAME,
            "embedding_chunk_ids": [chunk["chunk_id"] for chunk in chunks],
        },
    )
    create_vector_index(job_id)
    monkeypatch.setenv("WEBMIND_RETRIEVAL_MIN_SIMILARITY", "0.30")

    relevant = retrieval.retrieve_information(
        job_id,
        "What technology services does the company offer?",
        top_k=3,
    )
    unrelated = retrieval.retrieve_information(
        job_id,
        "How many moons does Jupiter have?",
        top_k=3,
    )

    assert relevant["retrieved_passages"][0]["chunk_id"] == first_chunk["chunk_id"]
    assert relevant["retrieval_status"] == "sufficient_context"
    assert unrelated["retrieval_status"] == "insufficient_context"
