import re
from dataclasses import dataclass
from typing import Any


_WORD_PATTERN = re.compile(r"[a-z0-9]+")
_CITATION_PATTERN = re.compile(r"\[(S\d+)\]")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
    "could", "did", "do", "does", "for", "from", "has", "have", "how", "in",
    "is", "it", "its", "may", "might", "of", "on", "or", "that", "the",
    "their", "them", "they", "this", "to", "was", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your",
}
_DETAIL_PATTERN = re.compile(
    r"(?:[$₹€£]\s?\d[\d,.]*\+?%?|"
    r"\b\d[\d,.]*(?:\+|st|nd|rd|th)?%?(?![\w+]))",
    flags=re.IGNORECASE,
)
_SERVICE_CUES = {
    "service", "services", "solution", "solutions", "provide", "provides",
    "offering", "offerings", "offer", "offers", "deliver", "delivers",
    "consulting", "development", "design", "marketing", "staffing",
    "recruitment", "healthcare", "mortgage", "automation", "cybersecurity",
    "security", "cloud", "analytics", "application", "applications",
}
_SOLUTION_CUES = _SERVICE_CUES | {
    "product", "products", "platform", "platforms", "technology", "technologies",
    "software", "tools", "built",
}
_ABOUT_CUES = {
    "company", "technology", "business", "mission", "values", "focus",
    "focused", "founded", "team", "partner", "partnerships", "about",
}
_INDUSTRY_CUES = {
    "industry", "industries", "customer", "customers", "client", "clients",
    "brand", "brands", "serve", "serving", "healthcare", "technology",
    "staffing", "mortgage", "businesses", "business",
}
_APPLICATION_CUES = {
    "application", "applications", "used", "use", "web", "desktop", "gui",
    "software", "development", "scripting", "automation", "data", "science",
}
_DEFINITION_CUES = {
    "language", "programming", "python", "learn", "easy", "general", "purpose",
    "interpreted", "object", "oriented",
}
_KNOWLEDGE_CUES = {
    "encyclopedia", "encyclopaedia", "free", "human", "reliable", "useful",
}


@dataclass(frozen=True)
class GroundedAnswer:
    answer: str
    sources: list[dict[str, str]]
    verified: bool
    method: str


def _words(text: str) -> list[str]:
    return _WORD_PATTERN.findall(text.casefold())


def _content_words(text: str) -> list[str]:
    return [word for word in _words(text) if len(word) > 2 and word not in _STOP_WORDS]


def _normalized_phrase(text: str) -> str:
    return " ".join(_words(text))


def _detail_key(text: str) -> str:
    return re.sub(r"[\s,]", "", text.casefold())


def _source_references(
    passages: list[dict[str, Any]],
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    source_ids: dict[str, str] = {}
    sources: dict[str, dict[str, str]] = {}
    for passage in passages:
        page_url = passage.get("page_url")
        page_title = passage.get("page_title")
        if (
            not isinstance(page_url, str)
            or not page_url.startswith(("http://", "https://"))
            or not isinstance(page_title, str)
            or not page_title.strip()
            or page_url in source_ids
        ):
            continue
        source_id = f"S{len(source_ids) + 1}"
        source_ids[page_url] = source_id
        sources[source_id] = {"page_title": page_title, "page_url": page_url}
    return source_ids, sources


def _source_passages(
    passages: list[dict[str, Any]],
    source_ids: dict[str, str],
) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for passage in passages:
        page_url = passage.get("page_url")
        text = passage.get("chunk_text")
        source_id = source_ids.get(page_url) if isinstance(page_url, str) else None
        if source_id and isinstance(text, str) and text.strip():
            result.setdefault(source_id, []).append(text)
    return result


def _compact_source_references(
    answer: str,
    source_ids: dict[str, str],
    source_metadata: dict[str, dict[str, str]],
    cited_ids: set[str],
) -> tuple[str, list[dict[str, str]]]:
    ordered_ids = [
        source_id for source_id in source_ids.values() if source_id in cited_ids
    ]
    compact_ids = {
        source_id: f"S{position}"
        for position, source_id in enumerate(ordered_ids, start=1)
    }
    compact_answer = _CITATION_PATTERN.sub(
        lambda match: f"[{compact_ids[match.group(1)]}]"
        if match.group(1) in compact_ids
        else match.group(0),
        answer,
    )
    sources = [source_metadata[source_id] for source_id in ordered_ids]
    return compact_answer, sources


def _has_exact_evidence(claim: str, passage: str) -> bool:
    claim_words = _content_words(claim)
    passage_words = _content_words(passage)
    if len(claim_words) < 2 or not passage_words:
        return False

    passage_word_set = set(passage_words)
    if any(word not in passage_word_set for word in claim_words):
        return False

    claim_details = [
        _detail_key(match.group(0))
        for match in _DETAIL_PATTERN.finditer(claim)
    ]
    passage_details = {
        _detail_key(match.group(0))
        for match in _DETAIL_PATTERN.finditer(passage)
    }
    if any(detail not in passage_details for detail in claim_details):
        return False

    claim_sequence = " ".join(claim_words)
    passage_sequence = " ".join(passage_words)
    claim_terms = claim_sequence.split()
    passage_terms = passage_sequence.split()
    required_phrase_length = min(4, len(claim_terms))
    return any(
        claim_terms[offset : offset + required_phrase_length]
        == passage_terms[index : index + required_phrase_length]
        for offset in range(len(claim_terms) - required_phrase_length + 1)
        for index in range(len(passage_terms) - required_phrase_length + 1)
    )


def _split_claims(answer: str) -> list[str]:
    claims: list[str] = []
    for sentence in re.split(
        r"(?<=\])\s+|(?<=[.!?])\s+(?!\[S\d+\])|\n+",
        answer.strip(),
    ):
        claim = sentence.strip()
        if claim and _content_words(_CITATION_PATTERN.sub("", claim)):
            claims.append(claim)
    return claims


def verify_generated_answer(
    answer: str,
    passages: list[dict[str, Any]],
) -> GroundedAnswer:
    source_ids, source_metadata = _source_references(passages)
    passages_by_source = _source_passages(passages, source_ids)
    accepted_claims: list[str] = []
    cited_ids: set[str] = set()

    for claim in _split_claims(answer):
        explicit_ids = set(_CITATION_PATTERN.findall(claim))
        if explicit_ids:
            candidate_ids = explicit_ids.intersection(passages_by_source)
        else:
            candidate_ids = set(passages_by_source)

        citationless_claim = re.sub(
            r"\s+([,.!?])",
            r"\1",
            _CITATION_PATTERN.sub("", claim),
        ).strip()
        for source_id in candidate_ids:
            if any(
                _has_exact_evidence(citationless_claim, passage)
                for passage in passages_by_source[source_id]
            ):
                accepted_claims.append(f"{citationless_claim} [{source_id}]")
                cited_ids.add(source_id)
                break

    if not accepted_claims:
        return GroundedAnswer("", [], False, "none")

    answer, sources = _compact_source_references(
        " ".join(accepted_claims),
        source_ids,
        source_metadata,
        cited_ids,
    )
    return GroundedAnswer(
        answer=answer,
        sources=sources,
        verified=True,
        method="exact_claim",
    )


def _question_cues(question: str) -> set[str]:
    normalized = question.casefold()
    if re.search(r"\b(knowledge|encyclopedia|encyclopaedia)\b", normalized):
        return _KNOWLEDGE_CUES
    if re.search(r"\b(contact|email|phone|telephone|address|location)\b", normalized):
        return {"contact"}
    if re.search(r"\b(industry|industries|customer|customers|client|clients|serve)\b", normalized):
        return _INDUSTRY_CUES
    if re.search(r"\b(product|products|solution|solutions|platform|capabilit)\b", normalized):
        return _SOLUTION_CUES
    if re.search(r"\b(service|services|provide|provides|offering|offerings)\b", normalized):
        return _SERVICE_CUES
    if re.search(r"\b(about|company|mission|values|who are|what does .* say)\b", normalized):
        return _ABOUT_CUES
    if "application" in normalized:
        return _APPLICATION_CUES
    if re.search(r"\bwhat is\b", normalized):
        return _DEFINITION_CUES
    return _SERVICE_CUES


def _candidate_excerpts(
    passage_text: str,
    *,
    contact_question: bool,
    personal_phone_question: bool,
) -> list[str]:
    if contact_question:
        matches: list[str] = []
        for match in re.finditer(
            r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}|"
            r"(?:\+?\d[\d\s().-]{7,}\d)",
            passage_text,
            flags=re.IGNORECASE,
        ):
            matched_value = match.group(0)
            is_phone = "@" not in matched_value
            if personal_phone_question and not is_phone:
                continue
            if is_phone and personal_phone_question:
                surrounding_text = passage_text[
                    max(0, match.start() - 120) : min(len(passage_text), match.end() + 80)
                ]
                if not re.search(
                    r"\b(personal|private|CEO|founder|director)\b.{0,80}"
                    r"\b(phone|mobile|telephone|number)\b|"
                    r"\b(phone|mobile|telephone|number)\b.{0,80}"
                    r"\b(personal|private|CEO|founder|director)\b",
                    surrounding_text,
                    flags=re.IGNORECASE,
                ):
                    continue
            preceding = passage_text[max(0, match.start() - 45) : match.start()]
            label_match = re.search(
                r"(?:email|e-mail|phone|mobile|telephone)\s*(?:address|number)?\s*:?\s*$",
                preceding,
                flags=re.IGNORECASE,
            )
            start = match.start() - len(label_match.group(0)) if label_match else match.start()
            excerpt = " ".join(passage_text[start : match.end()].split())
            if excerpt:
                matches.append(excerpt)
        if not personal_phone_question:
            location_matches = re.finditer(
                r"(?:our\s+)?location\s*:?\s+([^.!?\n]{8,180})",
                passage_text,
                flags=re.IGNORECASE,
            )
            for match in location_matches:
                excerpt = " ".join(match.group(0).split())
                if excerpt:
                    matches.append(excerpt)
        return matches

    excerpts: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", passage_text):
        excerpt = " ".join(sentence.split())
        if (
            len(_content_words(excerpt)) >= 5
            and not re.match(
                r"^(?:learn more|read more|click here|start your|our values|"
                r"who we are|what we do)\b",
                excerpt,
                flags=re.IGNORECASE,
            )
        ):
            excerpts.append(excerpt)
    return excerpts


def exact_passage_fallback(
    question: str,
    passages: list[dict[str, Any]],
    *,
    max_claims: int = 3,
) -> GroundedAnswer:
    source_ids, source_metadata = _source_references(passages)
    cues = _question_cues(question)
    contact_question = "contact" in cues
    personal_phone_question = bool(
        re.search(r"\b(personal|private|CEO|founder|director)\b", question, re.IGNORECASE)
        and re.search(r"\b(phone|mobile|telephone|number)\b", question, re.IGNORECASE)
    )
    minimum_relevance = 2 if cues == _KNOWLEDGE_CUES else 1
    candidates: list[tuple[int, int, str, str]] = []

    for passage_position, passage in enumerate(passages):
        page_url = passage.get("page_url")
        source_id = source_ids.get(page_url) if isinstance(page_url, str) else None
        passage_text = passage.get("chunk_text")
        if not source_id or not isinstance(passage_text, str):
            continue

        for excerpt in _candidate_excerpts(
            passage_text,
            contact_question=contact_question,
            personal_phone_question=personal_phone_question,
        ):
            content = set(_content_words(excerpt))
            if contact_question:
                if not re.search(
                    r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}|"
                    r"(?:\+?\d[\d\s().-]{7,}\d)",
                    excerpt,
                    flags=re.IGNORECASE,
                ):
                    continue
                relevance = 100
            else:
                relevance = len(content.intersection(cues))
                if relevance < minimum_relevance:
                    continue
            candidates.append((relevance, -passage_position, source_id, excerpt))

    candidates.sort(reverse=True)
    selected: list[str] = []
    cited_ids: set[str] = set()
    seen_excerpts: set[str] = set()
    for _, _, source_id, excerpt in candidates:
        normalized = _normalized_phrase(excerpt)
        if normalized in seen_excerpts:
            continue
        seen_excerpts.add(normalized)
        selected.append(f"{excerpt} [{source_id}]")
        cited_ids.add(source_id)
        if len(selected) >= max_claims:
            break

    if not selected:
        return GroundedAnswer("", [], False, "none")

    answer, sources = _compact_source_references(
        " ".join(selected),
        source_ids,
        source_metadata,
        cited_ids,
    )
    return GroundedAnswer(
        answer=answer,
        sources=sources,
        verified=True,
        method="exact_passage",
    )


def ground_answer(
    answer: str,
    question: str,
    passages: list[dict[str, Any]],
) -> GroundedAnswer:
    verified = verify_generated_answer(answer, passages)
    if verified.verified:
        return verified
    return exact_passage_fallback(question, passages)
