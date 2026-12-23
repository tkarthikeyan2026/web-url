from typing import Any

import requests

from app.services.llm.base import (
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMGenerationTimeoutError,
    LLMModelUnavailableError,
    LLMSettings,
    LLMError,
    ProviderHealth,
)


class OllamaProvider:
    def __init__(self, settings: LLMSettings) -> None:
        self.settings = settings

    def _error_detail(self, response: requests.Response) -> str:
        try:
            body: Any = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and isinstance(body.get("error"), str):
            return body["error"][:300]
        return response.text[:300]

    def _request_error(self, exc: requests.RequestException) -> LLMError:
        if isinstance(exc, requests.Timeout):
            return LLMGenerationTimeoutError(
                f"Ollama did not respond within {self.settings.timeout:g} seconds."
            )
        if isinstance(exc, requests.ConnectionError):
            return LLMConnectionError(
                f"Could not connect to Ollama at {self.settings.base_url}. "
                "Start Ollama with `ollama serve`."
            )
        return LLMConnectionError(f"Ollama request failed: {exc}")

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.settings.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": self.settings.temperature,
                "num_predict": self.settings.max_tokens,
            },
        }
        try:
            response = requests.post(
                f"{self.settings.base_url}/api/chat",
                json=payload,
                timeout=self.settings.timeout,
            )
        except requests.RequestException as exc:
            raise self._request_error(exc) from exc

        if response.status_code == 404:
            raise LLMModelUnavailableError(
                f"Ollama model '{self.settings.model}' is unavailable. "
                f"Download it with `ollama pull {self.settings.model}`."
            )
        if not 200 <= response.status_code < 300:
            detail = self._error_detail(response)
            raise LLMError(
                f"Ollama returned HTTP {response.status_code}: "
                f"{detail or 'generation failed'}"
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise LLMError("Ollama returned an invalid JSON response.") from exc
        message = body.get("message") if isinstance(body, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise LLMEmptyResponseError("Ollama returned an empty answer.")
        return content.strip()

    def health(self) -> ProviderHealth:
        try:
            response = requests.get(
                f"{self.settings.base_url}/api/tags",
                timeout=min(self.settings.timeout, 5.0),
            )
        except requests.RequestException as exc:
            error = self._request_error(exc)
            return ProviderHealth(
                connection_status="unavailable",
                available=False,
                error=str(error),
            )

        if response.status_code != 200:
            return ProviderHealth(
                connection_status="unavailable",
                available=False,
                error=(
                    f"Ollama returned HTTP {response.status_code}: "
                    f"{self._error_detail(response) or 'health check failed'}"
                ),
            )

        try:
            body = response.json()
        except ValueError:
            return ProviderHealth(
                connection_status="unavailable",
                available=False,
                error="Ollama returned an invalid model-list response.",
            )
        models = body.get("models") if isinstance(body, dict) else None
        if not isinstance(models, list):
            return ProviderHealth(
                connection_status="unavailable",
                available=False,
                error="Ollama model-list response did not contain a models list.",
            )

        installed_names = {
            name
            for model in models
            if isinstance(model, dict)
            for name in (model.get("name"), model.get("model"))
            if isinstance(name, str)
        }
        if self.settings.model not in installed_names:
            return ProviderHealth(
                connection_status="connected",
                available=False,
                error=(
                    f"Ollama is running, but model '{self.settings.model}' is not "
                    f"installed. Run `ollama pull {self.settings.model}`."
                ),
            )
        return ProviderHealth(connection_status="connected", available=True)
