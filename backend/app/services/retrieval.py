import os
from dataclasses import asdict, dataclass
from typing import Any

from app.services.context_builder import build_context
from app.services.embeddings import MODEL_NAME
from app.services.query_processing import (
    MAX_QUESTION_LENGTH,
    embed_question,
    prepare_question,
)
from app.services.vector_index import (
    IndexCorruptError,
    IndexNotCreatedError,
    get_vector_index_status,
    search_vector_index_by_embedding,
)


class RetrievalConfigurationError(RuntimeError):
    pass


@dataclass(frozen=True)
class RetrievalConfiguration:
    default_top_k: int = 5
    max_passages: int = 10
    minimum_similarity: float = 0.30
    max_context_tokens: int = 3000
    max_question_characters: int = MAX_QUESTION_LENGTH


def get_retrieval_configuration() -> RetrievalConfiguration:
    try:
        configuration = RetrievalConfiguration(
            max_passages=int(os.getenv("WEBMIND_RETRIEVAL_MAX_PASSAGES", "10")),
            minimum_similarity=float(
                os.getenv("WEBMIND_RETRIEVAL_MIN_SIMILARITY", "0.30")
            ),
            max_context_tokens=int(
                os.getenv("WEBMIND_RETRIEVAL_CONTEXT_MAX_TOKENS", "3000")
            ),
        )
    except ValueError as exc:
        raise RetrievalConfigurationError(
            "Retrieval settings must be valid numbers."
        ) from exc

    if not 1 <= configuration.max_passages <= 10:
        raise RetrievalConfigurationError(
            "WEBMIND_RETRIEVAL_MAX_PASSAGES must be between 1 and 10."
        )
    if not -1.0 <= configuration.minimum_similarity <= 1.0:
        raise RetrievalConfigurationError(
            "WEBMIND_RETRIEVAL_MIN_SIMILARITY must be between -1 and 1."
        )
    if configuration.max_context_tokens < 1:
        raise RetrievalConfigurationError(
            "WEBMIND_RETRIEVAL_CONTEXT_MAX_TOKENS must be at least one."
        )
    return configuration


def retrieval_status(job_id: str) -> dict[str, Any]:
    configuration = get_retrieval_configuration()
    index = get_vector_index_status(job_id)
    return {
        "job_id": index["job_id"],
        "index_available": index["index_status"] == "ready",
        "index_status": index["index_status"],
        "embedding_model": index["embedding_model"],
        "embedding_dimension": index["embedding_dimension"],
        "retrieval_configuration": asdict(configuration),
    }


def retrieve_information(
    job_id: str,
    question: str,
    *,
    top_k: int | None = None,
) -> dict[str, Any]:
    configuration = get_retrieval_configuration()
    requested_top_k = configuration.default_top_k if top_k is None else top_k
    if not 1 <= requested_top_k <= 10:
        raise ValueError("top_k must be between 1 and 10.")

    prepared = prepare_question(question)
    index_status = get_vector_index_status(job_id)
    if index_status["index_status"] == "not_created":
        raise IndexNotCreatedError("Create the website search index before retrieval.")
    if index_status["index_status"] != "ready":
        raise IndexCorruptError("The website search index is corrupted.")

    embedded_question = embed_question(prepared)
    candidate_limit = min(configuration.max_passages * 3, 50)
    candidates = search_vector_index_by_embedding(
        job_id,
        embedded_question.embedding,
        top_k=candidate_limit,
    )
    thresholded = [
        result
        for result in candidates
        if result["similarity_score"] >= configuration.minimum_similarity
    ]
    context = build_context(
        job_id=job_id,
        question=prepared.original_question,
        passages=thresholded[:candidate_limit],
        max_tokens=configuration.max_context_tokens,
        max_passages=min(requested_top_k, configuration.max_passages),
        tokenizer=embedded_question.tokenizer,
    )
    passages = context["context"]

    insufficient_context = not passages
    return {
        "question": prepared.original_question,
        "job_id": index_status["job_id"],
        "retrieval_status": (
            "insufficient_context" if insufficient_context else "sufficient_context"
        ),
        "retrieved_passage_count": len(passages),
        "retrieved_passages": passages,
        "similarity_scores": [item["similarity_score"] for item in passages],
        "source_page_titles": [item["page_title"] for item in passages],
        "source_urls": [item["page_url"] for item in passages],
        "context": context,
        "insufficient_context": insufficient_context,
        "similarity_threshold": configuration.minimum_similarity,
    }
