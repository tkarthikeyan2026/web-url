import logging
import threading
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
MODEL_MAX_SEQUENCE_LENGTH = 512


class EmbeddingModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class EmbeddingRuntime:
    model: Any
    tokenizer: Any


_runtime: EmbeddingRuntime | None = None
_runtime_lock = threading.Lock()


def _load_runtime() -> EmbeddingRuntime:
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_NAME, device="cpu")
        get_dimension = getattr(model, "get_embedding_dimension", None)
        dimension = (
            get_dimension()
            if callable(get_dimension)
            else model.get_sentence_embedding_dimension()
        )
        if dimension != EMBEDDING_DIMENSION:
            raise EmbeddingModelError(
                f"{MODEL_NAME} returned dimension {dimension}; expected "
                f"{EMBEDDING_DIMENSION}."
            )

        transformer = model[0]
        max_positions = getattr(
            getattr(getattr(transformer, "auto_model", None), "config", None),
            "max_position_embeddings",
            MODEL_MAX_SEQUENCE_LENGTH,
        )
        if max_positions < MODEL_MAX_SEQUENCE_LENGTH:
            raise EmbeddingModelError(
                f"{MODEL_NAME} supports at most {max_positions} tokens; "
                "the configured chunk size needs 502 positions."
            )
        model.max_seq_length = MODEL_MAX_SEQUENCE_LENGTH
        tokenizer = transformer.tokenizer
    except EmbeddingModelError:
        raise
    except Exception as exc:
        raise EmbeddingModelError(
            f"Could not load {MODEL_NAME}. Check model access and available disk "
            "space, then retry."
        ) from exc

    logger.info("Loaded embedding model %s on CPU", MODEL_NAME)
    return EmbeddingRuntime(model=model, tokenizer=tokenizer)


def get_embedding_runtime() -> EmbeddingRuntime:
    global _runtime
    if _runtime is None:
        with _runtime_lock:
            if _runtime is None:
                _runtime = _load_runtime()
    return _runtime


def encode_texts(
    texts: Sequence[str],
    *,
    batch_size: int = 32,
    runtime: EmbeddingRuntime | None = None,
) -> np.ndarray:
    if not texts:
        return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)
    if batch_size < 1:
        raise ValueError("Embedding batch size must be at least one.")

    embedding_runtime = runtime or get_embedding_runtime()
    try:
        encoded = embedding_runtime.model.encode(
            list(texts),
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        raise EmbeddingModelError(
            f"Embedding generation failed with {MODEL_NAME}: {exc}"
        ) from exc

    vectors = np.asarray(encoded, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape != (len(texts), EMBEDDING_DIMENSION):
        raise EmbeddingModelError(
            "The embedding model returned an unexpected shape "
            f"{vectors.shape}; expected ({len(texts)}, {EMBEDDING_DIMENSION})."
        )
    if not np.isfinite(vectors).all():
        raise EmbeddingModelError("The embedding model returned non-finite values.")

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise EmbeddingModelError("The embedding model returned a zero-length vector.")
    vectors /= norms
    return vectors
