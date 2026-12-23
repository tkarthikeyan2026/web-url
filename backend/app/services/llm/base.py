from dataclasses import dataclass
from typing import Protocol


class LLMError(RuntimeError):
    pass


class LLMConfigurationError(LLMError):
    pass


class LLMConnectionError(LLMError):
    pass


class LLMModelUnavailableError(LLMError):
    pass


class LLMGenerationTimeoutError(LLMError):
    pass


class LLMEmptyResponseError(LLMError):
    pass


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    base_url: str
    model: str
    timeout: float
    max_tokens: int
    temperature: float


@dataclass(frozen=True)
class ProviderHealth:
    connection_status: str
    available: bool
    error: str | None = None


class LLMProvider(Protocol):
    settings: LLMSettings

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        ...

    def health(self) -> ProviderHealth:
        ...
