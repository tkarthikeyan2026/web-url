import re
import unicodedata
import uuid
from collections.abc import Sequence
from typing import Any


_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
_SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?])\s+(?=[\"'“‘(\[]?[A-Z0-9])|(?<=[。！？])\s+",
    flags=re.UNICODE,
)


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    cleaned_lines: list[str] = []
    previous_line: str | None = None
    for raw_line in unicodedata.normalize("NFC", text).splitlines():
        line = " ".join(raw_line.split())
        if not line or line == previous_line:
            continue
        cleaned_lines.append(line)
        previous_line = line
    return "\n".join(cleaned_lines)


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


def _render_units(units: Sequence[tuple[str, str]]) -> str:
    lines: list[str] = []
    current_heading: str | None = None
    for heading, sentence in units:
        if heading and heading != current_heading:
            lines.append(heading)
            current_heading = heading
        elif not heading:
            current_heading = None
        lines.append(sentence)
    return "\n".join(lines)


def _split_long_sentence(
    sentence: str,
    heading: str,
    chunk_size: int,
    tokenizer: Any | None,
) -> list[tuple[str, str]]:
    if _token_count(_render_units([(heading, sentence)]), tokenizer) <= chunk_size:
        return [(heading, sentence)]

    words = sentence.split()
    segments: list[str] = []
    current_words: list[str] = []
    for word in words:
        if _token_count(_render_units([(heading, word)]), tokenizer) > chunk_size:
            if current_words:
                segments.append(" ".join(current_words))
                current_words = []
            fragments: list[str] = []
            fragment = ""
            for character in word:
                candidate_fragment = fragment + character
                if fragment and _token_count(
                    _render_units([(heading, candidate_fragment)]), tokenizer
                ) > chunk_size:
                    fragments.append(fragment)
                    fragment = character
                else:
                    fragment = candidate_fragment
            if fragment:
                fragments.append(fragment)
            segments.extend(fragments)
            continue

        candidate = " ".join([*current_words, word])
        if current_words and _token_count(
            _render_units([(heading, candidate)]), tokenizer
        ) > chunk_size:
            segments.append(" ".join(current_words))
            current_words = [word]
        else:
            current_words.append(word)
    if current_words:
        segments.append(" ".join(current_words))

    return [(heading, segment) for segment in segments]


def _make_units(
    text: str,
    headings: Sequence[str],
    chunk_size: int,
    tokenizer: Any | None,
) -> list[tuple[str, str]]:
    heading_set = {clean_text(heading) for heading in headings if clean_text(heading)}
    current_heading = ""
    units: list[tuple[str, str]] = []

    for line in text.splitlines():
        if line in heading_set:
            current_heading = line
            continue
        sentences = [
            part.strip()
            for part in _SENTENCE_BOUNDARY.split(line)
            if part.strip()
        ]
        for sentence in sentences:
            units.extend(
                _split_long_sentence(sentence, current_heading, chunk_size, tokenizer)
            )
    return units


def _overlap_suffix(
    units: Sequence[tuple[str, str]],
    overlap_tokens: int,
    tokenizer: Any | None,
) -> list[tuple[str, str]]:
    if overlap_tokens == 0:
        return []

    suffix: list[tuple[str, str]] = []
    for unit in reversed(units):
        candidate = [unit, *suffix]
        if _token_count(_render_units(candidate), tokenizer) > overlap_tokens:
            break
        suffix = candidate
    return suffix


def chunk_page_text(
    text: str,
    *,
    job_id: str,
    page_id: str,
    page_url: str,
    page_title: str,
    headings: Sequence[str] = (),
    chunk_size: int = 500,
    overlap: int = 75,
    tokenizer: Any | None = None,
) -> list[dict[str, Any]]:
    if chunk_size < 1:
        raise ValueError("Chunk size must be at least one token.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    units = _make_units(cleaned, headings, chunk_size, tokenizer)
    if not units:
        return []

    chunks: list[dict[str, Any]] = []
    current_units: list[tuple[str, str]] = []

    def append_chunk(chunk_units: Sequence[tuple[str, str]]) -> None:
        chunk_text = _render_units(chunk_units)
        if not chunk_text:
            return
        chunks.append(
            {
                "chunk_id": uuid.uuid4().hex,
                "job_id": job_id,
                "page_id": page_id,
                "page_url": page_url,
                "page_title": page_title,
                "chunk_index": len(chunks),
                "chunk_text": chunk_text,
                "token_count": _token_count(chunk_text, tokenizer),
            }
        )

    for unit in units:
        if not current_units:
            current_units = [unit]
            continue

        candidate = [*current_units, unit]
        if _token_count(_render_units(candidate), tokenizer) <= chunk_size:
            current_units = candidate
            continue

        append_chunk(current_units)
        current_units = [*_overlap_suffix(current_units, overlap, tokenizer), unit]
        while (
            len(current_units) > 1
            and _token_count(_render_units(current_units), tokenizer) > chunk_size
        ):
            current_units.pop(0)

    append_chunk(current_units)
    return chunks
