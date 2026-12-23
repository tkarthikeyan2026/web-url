import os
from unittest.mock import Mock

import pytest
import requests

from app.services.llm.base import (
    LLMConfigurationError,
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMGenerationTimeoutError,
    LLMModelUnavailableError,
    LLMSettings,
    ProviderHealth,
)
from app.services.llm.llm_factory import (
    create_llm_provider,
    get_llm_status,
    load_llm_settings,
)
from app.services.llm.ollama_provider import OllamaProvider
from app.services.llm.huggingface_local_provider import HuggingFaceLocalProvider
import torch


def response(status_code: int, body: dict) -> Mock:
    result = Mock()
    result.status_code = status_code
    result.json.return_value = body
    result.text = ""
    return result


def test_llm_settings_use_local_ollama_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "LLM_PROVIDER",
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL",
        "LLM_TIMEOUT",
        "LLM_MAX_TOKENS",
        "LLM_TEMPERATURE",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = load_llm_settings()

    assert settings.provider == "ollama"
    assert settings.base_url == "http://localhost:11434"
    assert settings.model == "qwen2.5:1.5b"
    assert settings.timeout == 120
    assert settings.max_tokens == 512
    assert settings.temperature == 0.1
    assert isinstance(create_llm_provider(settings), OllamaProvider)


def test_huggingface_local_settings_and_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "huggingface_local")
    monkeypatch.setenv("HF_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
    monkeypatch.setenv("HF_MAX_NEW_TOKENS", "64")
    monkeypatch.setenv("HF_DEVICE", "cpu")

    settings = load_llm_settings()
    provider = create_llm_provider(settings)

    assert settings.provider == "huggingface_local"
    assert settings.model == "Qwen/Qwen2.5-0.5B-Instruct"
    assert settings.max_tokens == 64
    assert isinstance(provider, HuggingFaceLocalProvider)


def test_llm_factory_reuses_provider_instance_for_same_settings() -> None:
    settings = LLMSettings(
        "huggingface_local",
        "http://localhost:11434",
        "cached-local-model",
        20,
        64,
        0.1,
    )

    assert create_llm_provider(settings) is create_llm_provider(settings)


def test_llm_status_reuses_the_local_model_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "huggingface_local")
    monkeypatch.setenv("HF_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
    provider_instances: list[int] = []

    def healthy(provider: HuggingFaceLocalProvider) -> ProviderHealth:
        provider_instances.append(id(provider))
        return ProviderHealth(connection_status="connected", available=True)

    monkeypatch.setattr(HuggingFaceLocalProvider, "health", healthy)

    assert get_llm_status()["available"] is True
    assert get_llm_status()["available"] is True
    assert len(provider_instances) == 2
    assert provider_instances[0] == provider_instances[1]


def test_huggingface_generate_returns_local_decoded_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = LLMSettings(
        "huggingface_local",
        "http://localhost:11434",
        "Qwen/Qwen2.5-0.5B-Instruct",
        20,
        64,
        0.1,
    )
    provider = HuggingFaceLocalProvider(settings)

    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            return "|".join(message["content"] for message in messages)

        def __call__(self, rendered, return_tensors):
            return {"input_ids": torch.tensor([[1, 2, 3]])}

        def decode(self, generated_ids, skip_special_tokens):
            assert generated_ids.tolist() == [4, 5]
            return " Grounded local answer "

    class FakeModel:
        def generate(self, **kwargs):
            assert kwargs["max_new_tokens"] == 64
            return torch.tensor([[1, 2, 3, 4, 5]])

    monkeypatch.setattr(
        provider,
        "_load",
        lambda: (FakeModel(), FakeTokenizer()),
    )
    monkeypatch.setenv("HF_DEVICE", "cpu")

    answer = provider.generate(
        system_prompt="Use only retrieved website context.",
        user_prompt='{"visitor_question":"Test"}',
    )

    assert answer == "Grounded local answer"


def test_llm_settings_validate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "unknown")

    with pytest.raises(LLMConfigurationError):
        load_llm_settings()


def test_ollama_generate_sends_configured_chat_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = LLMSettings("ollama", "http://localhost:11434", "local-model", 12, 72, 0.2)
    post = Mock(return_value=response(200, {"message": {"content": " Grounded answer "}}))
    monkeypatch.setattr(requests, "post", post)

    answer = OllamaProvider(settings).generate(
        system_prompt="Use the retrieved passages only.",
        user_prompt='{"question":"What is offered?"}',
    )

    assert answer == "Grounded answer"
    assert post.call_args.kwargs["json"] == {
        "model": "local-model",
        "stream": False,
        "messages": [
            {"role": "system", "content": "Use the retrieved passages only."},
            {"role": "user", "content": '{"question":"What is offered?"}'},
        ],
        "options": {"temperature": 0.2, "num_predict": 72},
    }
    assert post.call_args.kwargs["timeout"] == 12


@pytest.mark.parametrize(
    ("exception", "expected_error"),
    [
        (requests.ConnectionError("refused"), LLMConnectionError),
        (requests.Timeout("timed out"), LLMGenerationTimeoutError),
    ],
)
def test_ollama_generate_reports_connection_and_timeout_errors(
    monkeypatch: pytest.MonkeyPatch,
    exception: requests.RequestException,
    expected_error: type[Exception],
) -> None:
    monkeypatch.setattr(requests, "post", Mock(side_effect=exception))
    provider = OllamaProvider(
        LLMSettings("ollama", "http://localhost:11434", "local-model", 12, 72, 0.2)
    )

    with pytest.raises(expected_error):
        provider.generate(system_prompt="system", user_prompt="question")


def test_ollama_generate_reports_missing_model_and_empty_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = OllamaProvider(
        LLMSettings("ollama", "http://localhost:11434", "local-model", 12, 72, 0.2)
    )
    monkeypatch.setattr(requests, "post", Mock(return_value=response(404, {})))

    with pytest.raises(LLMModelUnavailableError):
        provider.generate(system_prompt="system", user_prompt="question")

    monkeypatch.setattr(
        requests,
        "post",
        Mock(return_value=response(200, {"message": {"content": "  "}})),
    )
    with pytest.raises(LLMEmptyResponseError):
        provider.generate(system_prompt="system", user_prompt="question")


def test_ollama_health_reports_connection_and_model_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = LLMSettings("ollama", "http://localhost:11434", "local-model", 12, 72, 0.2)
    provider = OllamaProvider(settings)
    get = Mock(return_value=response(200, {"models": [{"name": "another-model"}]}))
    monkeypatch.setattr(requests, "get", get)

    health = provider.health()
    assert health.connection_status == "connected"
    assert health.available is False
    assert "ollama pull local-model" in (health.error or "")

    get.return_value = response(200, {"models": [{"name": "local-model"}]})
    health = provider.health()
    assert health.connection_status == "connected"
    assert health.available is True

    get.side_effect = requests.ConnectionError("refused")
    health = provider.health()
    assert health.connection_status == "unavailable"
    assert health.available is False
    assert health.error


def test_llm_status_reports_configuration_and_provider_health(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "unknown")

    status = get_llm_status()

    assert status["provider"] == "unknown"
    assert status["available"] is False
    assert status["connection_status"] == "misconfigured"
    assert status["error"]


@pytest.mark.skipif(
    os.getenv("WEBMIND_RUN_REAL_OLLAMA_TESTS") != "1",
    reason="Set WEBMIND_RUN_REAL_OLLAMA_TESTS=1 to test a running local Ollama model.",
)
def test_real_ollama_generation_when_configured_model_is_available() -> None:
    provider = create_llm_provider()
    health = provider.health()
    if not health.available:
        pytest.skip(health.error or "Configured Ollama model is unavailable.")

    answer = provider.generate(
        system_prompt="Reply with a short greeting.",
        user_prompt="Say hello.",
    )

    assert answer.strip()


@pytest.mark.skipif(
    os.getenv("WEBMIND_RUN_REAL_HUGGINGFACE_TESTS") != "1",
    reason="Set WEBMIND_RUN_REAL_HUGGINGFACE_TESTS=1 to download/load a local Hugging Face model.",
)
def test_real_huggingface_local_generation_when_model_is_available() -> None:
    provider = create_llm_provider()
    health = provider.health()
    if not health.available:
        pytest.skip(health.error or "Configured Hugging Face model is unavailable.")

    answer = provider.generate(
        system_prompt="Reply with a short greeting.",
        user_prompt="Say hello.",
    )

    assert answer.strip()
