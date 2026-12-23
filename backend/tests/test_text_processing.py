import re

import pytest

from app.services.text_processing import chunk_page_text, clean_text


class SimpleTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


class FullLengthTokenizer:
    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        verbose: bool = True,
    ) -> list[str]:
        assert verbose is False
        return text.split()


def test_clean_text_normalizes_whitespace_and_removes_duplicate_lines() -> None:
    cleaned = clean_text("  Café\tmenu  \n\nCafé menu\nSecond\u00a0line ")

    assert cleaned == "Café menu\nSecond line"


def test_empty_page_text_produces_no_chunks() -> None:
    chunks = chunk_page_text(
        " \n\t ",
        job_id="job-1",
        page_id="page-1",
        page_url="https://example.com/",
        page_title="Empty",
    )

    assert chunks == []


def test_chunks_preserve_sentence_and_heading_context_and_metadata() -> None:
    sentences = [f"Sentence {index} has a few words." for index in range(12)]
    chunks = chunk_page_text(
        "Guide\n" + " ".join(sentences),
        job_id="job-123",
        page_id="page-456",
        page_url="https://example.com/guide",
        page_title="Guide",
        headings=["Guide"],
        chunk_size=40,
        overlap=8,
        tokenizer=SimpleTokenizer(),
    )

    assert len(chunks) > 1
    assert all(chunk["token_count"] <= 40 for chunk in chunks)
    assert all(chunk["page_id"] == "page-456" for chunk in chunks)
    assert all(chunk["job_id"] == "job-123" for chunk in chunks)
    assert all(chunk["page_url"] == "https://example.com/guide" for chunk in chunks)
    assert all(chunk["page_title"] == "Guide" for chunk in chunks)
    assert [chunk["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert len({chunk["chunk_id"] for chunk in chunks}) == len(chunks)
    assert all(chunk["chunk_text"].startswith("Guide\n") for chunk in chunks)

    first_sentences = chunks[0]["chunk_text"].splitlines()[1:]
    second_sentences = chunks[1]["chunk_text"].splitlines()[1:]
    assert first_sentences[-1] == second_sentences[0]


def test_long_sentences_are_split_without_exceeding_target_size() -> None:
    chunks = chunk_page_text(
        " ".join(["word"] * 80) + ".",
        job_id="job-1",
        page_id="page-1",
        page_url="https://example.com/",
        page_title="Long",
        chunk_size=20,
        overlap=3,
        tokenizer=SimpleTokenizer(),
    )

    assert len(chunks) > 1
    assert all(chunk["token_count"] <= 20 for chunk in chunks)


def test_long_sentences_use_full_tokenizer_count_when_splitting() -> None:
    chunks = chunk_page_text(
        " ".join(["word"] * 700) + ".",
        job_id="job-1",
        page_id="page-1",
        page_url="https://example.com/",
        page_title="Long",
        chunk_size=500,
        overlap=0,
        tokenizer=FullLengthTokenizer(),
    )

    assert len(chunks) == 2
    assert [chunk["token_count"] for chunk in chunks] == [500, 200]


def test_chunk_settings_are_validated() -> None:
    with pytest.raises(ValueError, match="smaller than chunk size"):
        chunk_page_text(
            "Text.",
            job_id="job-1",
            page_id="page-1",
            page_url="https://example.com/",
            page_title="Example",
            chunk_size=5,
            overlap=5,
        )
