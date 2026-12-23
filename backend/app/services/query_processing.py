from dataclasses import dataclass
from typing import Any

import numpy as np

from app.services.embeddings import (
    EmbeddingRuntime,
    encode_texts,
    get_embedding_runtime,
)

MAX_QUESTION_LENGTH = 2000


class QueryValidationError(ValueError):
    pass


@dataclass(frozen=True)
class PreparedQuestion:
    original_question: str
    normalized_question: str


@dataclass(frozen=True)
class EmbeddedQuestion:
    prepared: PreparedQuestion
    embedding: np.ndarray
    tokenizer: Any


def prepare_question(question: str) -> PreparedQuestion:
    if not isinstance(question, str):
        raise QueryValidationError("Question must be text.")
    if len(question) > MAX_QUESTION_LENGTH:
        raise QueryValidationError(
            f"Question must be no longer than {MAX_QUESTION_LENGTH} characters."
        )

    normalized_question = " ".join(question.split())
    if not normalized_question:
        raise QueryValidationError("Question must not be empty.")
    return PreparedQuestion(
        original_question=question,
        normalized_question=normalized_question,
    )


def embed_question(prepared: PreparedQuestion) -> EmbeddedQuestion:
    runtime: EmbeddingRuntime = get_embedding_runtime()
    embedding = encode_texts(
        [prepared.normalized_question],
        runtime=runtime,
    )

    return EmbeddedQuestion(
        prepared=prepared,
        embedding=embedding,
        tokenizer=runtime.tokenizer,
    )
