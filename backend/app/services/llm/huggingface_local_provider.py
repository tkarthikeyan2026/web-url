import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any

import torch

from app.services.llm.base import (
    LLMEmptyResponseError,
    LLMError,
    LLMGenerationTimeoutError,
    LLMModelUnavailableError,
    LLMSettings,
    ProviderHealth,
)


class HuggingFaceLocalProvider:
    def __init__(self, settings: LLMSettings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._loaded_model: Any | None = None
        self._loaded_tokenizer: Any | None = None
        self._load_error: str | None = None

    def _device(self) -> str:
        import os

        configured = os.getenv("HF_DEVICE", "cpu").strip().lower()
        if configured == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if configured == "cuda" and not torch.cuda.is_available():
            return "cpu"
        if configured not in {"cpu", "cuda"}:
            return "cpu"
        return configured

    def _load(self) -> tuple[Any, Any]:
        if self._loaded_model is not None and self._loaded_tokenizer is not None:
            return self._loaded_model, self._loaded_tokenizer
        if self._load_error is not None:
            raise LLMModelUnavailableError(self._load_error)

        with self._lock:
            if self._loaded_model is not None and self._loaded_tokenizer is not None:
                return self._loaded_model, self._loaded_tokenizer
            if self._load_error is not None:
                raise LLMModelUnavailableError(self._load_error)

            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(
                    self.settings.model,
                    trust_remote_code=False,
                    local_files_only=False,
                )
                cpu_bf16 = getattr(torch.backends.cpu, "has_bf16", None)
                has_cpu_bf16 = (
                    callable(cpu_bf16) and cpu_bf16()
                    if callable(cpu_bf16)
                    else bool(cpu_bf16)
                )
                dtype = (
                    torch.bfloat16
                    if torch.cuda.is_available() or has_cpu_bf16
                    else torch.float32
                )
                model = AutoModelForCausalLM.from_pretrained(
                    self.settings.model,
                    trust_remote_code=False,
                    local_files_only=False,
                    dtype=dtype,
                )
                device = self._device()
                model.to(device)
                model.eval()
            except Exception as exc:
                detail = str(exc).strip()[:300] or exc.__class__.__name__
                self._load_error = (
                    f"Could not load local Hugging Face model "
                    f"'{self.settings.model}': {detail}"
                )
                raise LLMModelUnavailableError(self._load_error) from exc

            self._loaded_model = model
            self._loaded_tokenizer = tokenizer
            return model, tokenizer

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                self._generate,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            try:
                return future.result(timeout=self.settings.timeout)
            except FuturesTimeoutError as exc:
                raise LLMGenerationTimeoutError(
                    f"Local Hugging Face generation did not finish within "
                    f"{self.settings.timeout:g} seconds."
                ) from exc

    def _generate(self, *, system_prompt: str, user_prompt: str) -> str:
        model, tokenizer = self._load()
        device = self._device()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        apply_template = getattr(tokenizer, "apply_chat_template", None)
        if callable(apply_template):
            rendered = apply_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            rendered = f"{system_prompt}\n\n{user_prompt}"

        try:
            inputs = tokenizer(rendered, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=self.settings.max_tokens,
                    do_sample=self.settings.temperature > 0,
                    temperature=self.settings.temperature,
                    pad_token_id=(
                        tokenizer.pad_token_id
                        if tokenizer.pad_token_id is not None
                        else tokenizer.eos_token_id
                    ),
                )
        except Exception as exc:
            raise LLMError(f"Local Hugging Face generation failed: {exc}") from exc

        input_length = inputs["input_ids"].shape[-1]
        generated_ids = output_ids[0][input_length:]
        try:
            answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        except Exception as exc:
            raise LLMError(f"Could not decode the local model response: {exc}") from exc
        if not answer:
            raise LLMEmptyResponseError(
                "The local Hugging Face model returned an empty answer."
            )
        return answer

    def health(self) -> ProviderHealth:
        try:
            model, _ = self._load()
            if model is None:
                raise LLMModelUnavailableError("The local model did not load.")
            return ProviderHealth(
                connection_status="connected",
                available=True,
            )
        except LLMError as exc:
            return ProviderHealth(
                connection_status="unavailable",
                available=False,
                error=str(exc),
            )
