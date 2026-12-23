import os
import threading
from collections.abc import Callable
from urllib.parse import urlsplit

from app.services.llm.base import (
    LLMConfigurationError,
    LLMProvider,
    LLMSettings,
)
from app.services.llm.ollama_provider import OllamaProvider
from app.services.llm.huggingface_local_provider import HuggingFaceLocalProvider

DEFAULT_PROVIDER = "ollama"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:1.5b"
DEFAULT_HUGGINGFACE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

ProviderFactory = Callable[[LLMSettings], LLMProvider]
_provider_factories: dict[str, ProviderFactory] = {
    "ollama": OllamaProvider,
    "huggingface_local": HuggingFaceLocalProvider,
}
_provider_lock = threading.RLock()
_cached_settings: LLMSettings | None = None
_cached_provider: LLMProvider | None = None


def register_llm_provider(name: str, factory: ProviderFactory) -> None:
    global _cached_provider, _cached_settings
    normalized_name = name.strip().lower()
    if not normalized_name:
        raise ValueError("Provider name must not be empty.")
    with _provider_lock:
        _provider_factories[normalized_name] = factory
        _cached_settings = None
        _cached_provider = None


def configured_model_name() -> str:
    provider = os.getenv("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    if provider == "huggingface_local":
        return (
            os.getenv("HF_MODEL_ID", DEFAULT_HUGGINGFACE_MODEL).strip()
            or DEFAULT_HUGGINGFACE_MODEL
        )
    return os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL


def load_llm_settings() -> LLMSettings:
    provider = os.getenv("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    base_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
    model = configured_model_name()
    max_tokens_default = (
        os.getenv("HF_MAX_NEW_TOKENS", "300")
        if provider == "huggingface_local"
        else "512"
    )

    try:
        timeout = float(os.getenv("LLM_TIMEOUT", "120"))
        max_tokens = int(os.getenv("LLM_MAX_TOKENS", max_tokens_default))
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    except ValueError as exc:
        raise LLMConfigurationError(
            "LLM_TIMEOUT, LLM_MAX_TOKENS, and LLM_TEMPERATURE must be numeric."
        ) from exc

    parsed_url = urlsplit(base_url)
    if provider not in _provider_factories or not model:
        raise LLMConfigurationError(
            "LLM configuration is invalid. Check LLM_PROVIDER, OLLAMA_BASE_URL, "
            "and OLLAMA_MODEL."
        )
    if provider == "ollama" and (
        parsed_url.scheme not in {"http", "https"}
        or not parsed_url.netloc
        or parsed_url.username is not None
        or parsed_url.password is not None
    ):
        raise LLMConfigurationError(
            "LLM configuration is invalid. Check LLM_PROVIDER, OLLAMA_BASE_URL, "
            "and OLLAMA_MODEL."
        )
    if not 0 < timeout <= 600:
        raise LLMConfigurationError("LLM_TIMEOUT must be greater than 0 and at most 600.")
    if not 1 <= max_tokens <= 8192:
        raise LLMConfigurationError("LLM_MAX_TOKENS must be between 1 and 8192.")
    if not 0 <= temperature <= 2:
        raise LLMConfigurationError("LLM_TEMPERATURE must be between 0 and 2.")

    return LLMSettings(
        provider=provider,
        base_url=base_url,
        model=model,
        timeout=timeout,
        max_tokens=max_tokens,
        temperature=temperature,
    )


def create_llm_provider(settings: LLMSettings | None = None) -> LLMProvider:
    global _cached_provider, _cached_settings
    selected_settings = settings or load_llm_settings()
    with _provider_lock:
        if _cached_settings == selected_settings and _cached_provider is not None:
            return _cached_provider

        factory = _provider_factories.get(selected_settings.provider)
        if factory is None:
            raise LLMConfigurationError(
                f"LLM provider '{selected_settings.provider}' is not registered."
            )
        _cached_provider = factory(selected_settings)
        _cached_settings = selected_settings
        return _cached_provider


def get_llm_status() -> dict[str, str | bool | None]:
    provider_name = os.getenv("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    model_name = configured_model_name()
    try:
        provider = create_llm_provider()
    except LLMConfigurationError as exc:
        return {
            "provider": provider_name,
            "model_name": model_name,
            "connection_status": "misconfigured",
            "available": False,
            "error": str(exc),
        }

    health = provider.health()
    return {
        "provider": provider.settings.provider,
        "model_name": provider.settings.model,
        "connection_status": health.connection_status,
        "available": health.available,
        "error": health.error,
    }
