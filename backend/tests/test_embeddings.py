import os

import numpy as np
import pytest

from app.services import embeddings


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.arguments: list[dict[str, object]] = []

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        self.calls.append(list(texts))
        self.arguments.append(kwargs)
        vectors = np.zeros((len(texts), embeddings.EMBEDDING_DIMENSION), dtype=np.float32)
        for index in range(len(texts)):
            vectors[index, 0] = index + 3
            vectors[index, 1] = 4
        return vectors


def test_embeddings_have_expected_dimension_and_unit_norm() -> None:
    model = FakeModel()
    runtime = embeddings.EmbeddingRuntime(model=model, tokenizer=object())

    vectors = embeddings.encode_texts(
        ["first", "second"],
        batch_size=2,
        runtime=runtime,
    )

    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1.0, 1.0])
    assert model.arguments[0]["normalize_embeddings"] is True
    assert model.arguments[0]["batch_size"] == 2


def test_embedding_runtime_is_loaded_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = embeddings.EmbeddingRuntime(model=FakeModel(), tokenizer=object())
    calls = 0

    def load_runtime() -> embeddings.EmbeddingRuntime:
        nonlocal calls
        calls += 1
        return runtime

    monkeypatch.setattr(embeddings, "_runtime", None)
    monkeypatch.setattr(embeddings, "_load_runtime", load_runtime)

    assert embeddings.get_embedding_runtime() is runtime
    assert embeddings.get_embedding_runtime() is runtime
    assert calls == 1


@pytest.mark.skipif(
    os.getenv("WEBMIND_RUN_REAL_MODEL_TESTS") != "1",
    reason="Set WEBMIND_RUN_REAL_MODEL_TESTS=1 to download/load the real model.",
)
def test_real_sentence_transformer_model_returns_normalized_384d_vectors() -> None:
    runtime = embeddings.get_embedding_runtime()

    vectors = embeddings.encode_texts(
        ["A sentence for a real CPU embedding integration test."],
        runtime=runtime,
    )

    assert vectors.shape == (1, 384)
    np.testing.assert_allclose(np.linalg.norm(vectors[0]), 1.0, atol=1e-5)
