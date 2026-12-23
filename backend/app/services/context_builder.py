import re
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Any


_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
DUPLICATE_SIMILARITY_THRESHOLD = 0.9


def _normalized_words(text: str) -> list[str]:
    return " ".join(text.casefold().split()).split()


def _is_duplicate(
    candidate: dict[str, Any],
    accepted: Sequence[dict[str, Any]],
) -> bool:
    text = candidate.get("chunk_text")
    if not isinstance(text, str) or not text.strip():
        return True

    normalized_text = " ".join(text.casefold().split())
    words = _normalized_words(text)
    if not words:
        return True

    for existing in accepted:
        existing_text = existing["chunk_text"]
        normalized_existing = " ".join(existing_text.casefold().split())
        if normalized_text == normalized_existing:
            return True
        if candidate.get("page_url") != existing.get("page_url"):
            continue
        existing_words = _normalized_words(existing_text)
        if SequenceMatcher(None, words, existing_words, autojunk=False).ratio() >= (
            DUPLICATE_SIMILARITY_THRESHOLD
        ):
            return True
    return False


def deduplicate_passages(
    passages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    unique_passages: list[dict[str, Any]] = []
    for passage in passages:
        if not isinstance(passage, dict) or _is_duplicate(passage, unique_passages):
            continue
        unique_passages.append(passage)
    return unique_passages


def _token_count(text: str, tokenizer: Any | None) -> int:
    if tokenizer is None:
        return len(_TOKEN_PATTERN.findall(text))
    try:
        return len(tokenizer.encode(text, add_special_tokens=False, verbose=False))
    except TypeError:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            return len(tokenizer.encode(text))


def _format_context(context: Sequence[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"Source: {item['page_title']}\n"
        f"URL: {item['page_url']}\n"
        f"Passage:\n{item['chunk_text']}"
        for item in context
    )


def build_context(
    *,
    job_id: str,
    question: str,
    passages: Sequence[dict[str, Any]],
    max_tokens: int,
    max_passages: int | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    if max_tokens < 1:
        raise ValueError("Context token limit must be at least one.")
    if max_passages is not None and max_passages < 1:
        raise ValueError("Context passage limit must be at least one.")

    context: list[dict[str, Any]] = []
    sources: list[dict[str, str]] = []
    seen_sources: set[str] = set()

    for passage in passages:
        if not isinstance(passage, dict) or _is_duplicate(passage, context):
            continue
        page_title = passage.get("page_title")
        page_url = passage.get("page_url")
        chunk_text = passage.get("chunk_text")
        if (
            not isinstance(page_title, str)
            or not isinstance(page_url, str)
            or not isinstance(chunk_text, str)
        ):
            continue

        item = {
            "chunk_id": passage.get("chunk_id"),
            "page_title": page_title,
            "page_url": page_url,
            "chunk_index": passage.get("chunk_index"),
            "chunk_text": chunk_text,
            "similarity_score": float(passage["similarity_score"]),
        }
        candidate_context = [*context, item]
        candidate_text = _format_context(candidate_context)
        if _token_count(candidate_text, tokenizer) > max_tokens:
            continue

        context.append(item)
        if page_url not in seen_sources:
            sources.append({"title": page_title, "url": page_url})
            seen_sources.add(page_url)
        if max_passages is not None and len(context) >= max_passages:
            break

    context_text = _format_context(context)
    return {
        "job_id": job_id,
        "question": question,
        "context": context,
        "sources": sources,
        "context_text": context_text,
        "context_token_count": _token_count(context_text, tokenizer),
    }
