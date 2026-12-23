from app.services.answer_grounding import (
    exact_passage_fallback,
    ground_answer,
    verify_generated_answer,
)


SERVICES_URL = "https://example.com/services"
ABOUT_URL = "https://example.com/about"


def passage(url: str, title: str, text: str) -> dict:
    return {
        "page_url": url,
        "page_title": title,
        "chunk_text": text,
        "similarity_score": 0.9,
    }


def test_fully_supported_claim_is_retained_with_its_source() -> None:
    source = passage(
        SERVICES_URL,
        "Services",
        "The company provides cloud consulting services.",
    )

    result = verify_generated_answer(
        "The company provides cloud consulting services. [S1]",
        [source],
    )

    assert result.verified is True
    assert result.answer == "The company provides cloud consulting services. [S1]"
    assert result.sources == [
        {"page_title": "Services", "page_url": SERVICES_URL}
    ]


def test_unsupported_claim_is_removed_when_a_supported_claim_remains() -> None:
    source = passage(
        SERVICES_URL,
        "Services",
        "The company provides cloud consulting services.",
    )

    result = verify_generated_answer(
        "The company provides cloud consulting services. "
        "The company owns an international satellite fleet. [S1]",
        [source],
    )

    assert result.answer == "The company provides cloud consulting services. [S1]"


def test_unsupported_list_item_falls_back_to_exact_passage() -> None:
    source = passage(
        SERVICES_URL,
        "Services",
        "NYB Infotech provides web development and cloud consulting services.",
    )

    result = ground_answer(
        "NYB Infotech provides web development, cloud consulting, and About NYB Infotech. [S1]",
        "What services does this company provide?",
        [source],
    )

    assert result.method == "exact_passage"
    assert "About NYB Infotech" not in result.answer
    assert "NYB Infotech provides web development and cloud consulting services." in result.answer


def test_unsupported_numbers_and_dates_do_not_pass_verification() -> None:
    source = passage(
        ABOUT_URL,
        "About",
        "The company was established in 2018.",
    )

    number_result = verify_generated_answer(
        "The company was established in 2018 and has more than 500 employees. [S1]",
        [source],
    )
    date_result = verify_generated_answer(
        "The company was established in 2020. [S1]",
        [source],
    )

    assert number_result.verified is False
    assert date_result.verified is False


def test_numeric_symbols_and_plus_suffix_must_match_the_passage() -> None:
    source = passage(
        ABOUT_URL,
        "About",
        "The company serves 20+ brands and pricing starts at $500.",
    )

    supported_count = verify_generated_answer(
        "The company serves 20+ brands. [S1]",
        [source],
    )
    unsupported_currency = verify_generated_answer(
        "Pricing starts at 500. [S1]",
        [source],
    )
    unsupported_plus = verify_generated_answer(
        "The company serves 20 brands. [S1]",
        [source],
    )

    assert supported_count.verified is True
    assert unsupported_currency.verified is False
    assert unsupported_plus.verified is False


def test_unsupported_service_or_product_claim_is_not_verified() -> None:
    source = passage(
        SERVICES_URL,
        "Services",
        "The company provides web development services.",
    )

    unsupported_service = verify_generated_answer(
        "The company provides web development and satellite manufacturing. [S1]",
        [source],
    )
    unsupported_product = verify_generated_answer(
        "The company offers the SkyForge product platform. [S1]",
        [source],
    )

    assert unsupported_service.verified is False
    assert unsupported_product.verified is False


def test_wrong_source_citation_is_rejected_and_fallback_uses_supporting_page() -> None:
    sources = [
        passage(
            SERVICES_URL,
            "Services",
            "The company provides cloud consulting services.",
        ),
        passage(
            ABOUT_URL,
            "About",
            "The company builds long-term partnerships.",
        ),
    ]

    wrong_citation = verify_generated_answer(
        "The company provides cloud consulting services. [S2]",
        sources,
    )
    fallback = ground_answer(
        "The company provides cloud consulting services. [S2]",
        "What services does the company provide?",
        sources,
    )

    assert wrong_citation.verified is False
    assert fallback.sources == [
        {"page_title": "Services", "page_url": SERVICES_URL}
    ]
    assert "[S1]" in fallback.answer


def test_multiple_claims_keep_source_references_for_distinct_passages() -> None:
    sources = [
        passage(
            SERVICES_URL,
            "Services",
            "The company provides cloud consulting services.",
        ),
        passage(
            ABOUT_URL,
            "About",
            "The company was established in 2018.",
        ),
    ]

    result = verify_generated_answer(
        "The company provides cloud consulting services. [S1] "
        "The company was established in 2018. [S2]",
        sources,
    )

    assert result.verified is True
    assert result.answer.count("[S1]") == 1
    assert result.answer.count("[S2]") == 1
    assert result.sources == [
        {"page_title": "Services", "page_url": SERVICES_URL},
        {"page_title": "About", "page_url": ABOUT_URL},
    ]


def test_source_references_match_the_compact_returned_source_list() -> None:
    sources = [
        passage(
            "https://example.com/community",
            "Community",
            "The company supports local communities.",
        ),
        passage(
            SERVICES_URL,
            "Services",
            "The company provides cloud consulting services.",
        ),
        passage(
            ABOUT_URL,
            "About",
            "The company was established in 2018.",
        ),
    ]

    result = verify_generated_answer(
        "The company provides cloud consulting services. [S2] "
        "The company was established in 2018. [S3]",
        sources,
    )

    assert result.answer.endswith("[S1] The company was established in 2018. [S2]")
    assert result.sources == [
        {"page_title": "Services", "page_url": SERVICES_URL},
        {"page_title": "About", "page_url": ABOUT_URL},
    ]


def test_exact_fallback_returns_relevant_verbatim_evidence_only() -> None:
    sources = [
        passage(
            SERVICES_URL,
            "Services",
            "Software Development Custom applications tailored to business goals. "
            "The company was founded in 2018.",
        ),
        passage(
            ABOUT_URL,
            "About",
            "About NYB Infotech. We are a technology company focused on IT solutions.",
        ),
    ]

    result = exact_passage_fallback(
        "What services does this company provide?",
        sources,
    )

    assert result.verified is True
    assert "Software Development Custom applications tailored to business goals." in result.answer
    assert "founded in 2018" not in result.answer
    assert result.sources == [
        {"page_title": "Services", "page_url": SERVICES_URL}
    ]


def test_exact_fallback_skips_navigation_and_heading_copy() -> None:
    source = passage(
        ABOUT_URL,
        "About",
        "Learn more about NYB Infotech, our background, and how we deliver value. "
        "Our agile approach and experienced team help deliver high-quality solutions within committed timelines.",
    )

    result = exact_passage_fallback(
        "What does the company say about itself?",
        [source],
    )

    assert "Learn more about NYB Infotech" not in result.answer
    assert "Our agile approach and experienced team" in result.answer


def test_knowledge_question_does_not_select_unrelated_privacy_text() -> None:
    source = passage(
        "https://www.wikipedia.org/",
        "Wikipedia",
        "The rare few who give do so because Wikipedia provides them with useful knowledge. "
        "By submitting, you are agreeing to our donor privacy policy and sharing your "
        "information with the Wikimedia Foundation and its service providers. "
        "Most people donate because Wikipedia is the internet we were promised: useful, "
        "free, and filled with reliable, human-created knowledge.",
    )

    result = exact_passage_fallback(
        "How does Wikipedia describe its knowledge?",
        [source],
    )

    assert "useful, free, and filled with reliable, human-created knowledge" in result.answer
    assert "donor privacy policy" not in result.answer
    assert "Wikimedia Foundation" not in result.answer
    assert result.answer.count("[S1]") == 1
    assert result.sources == [
        {"page_title": "Wikipedia", "page_url": "https://www.wikipedia.org/"}
    ]


def test_no_relevant_evidence_and_malformed_output_produce_no_verified_claim() -> None:
    sources = [
        passage(
            ABOUT_URL,
            "About",
            "Our values include empathy, integrity, and collaboration.",
        )
    ]

    malformed = verify_generated_answer("{not valid answer [S99]", sources)
    no_evidence = exact_passage_fallback(
        "What are the company's services?",
        sources,
    )

    assert malformed.verified is False
    assert no_evidence.verified is False
    assert no_evidence.sources == []


def test_personal_phone_fallback_does_not_return_general_company_contacts() -> None:
    source = passage(
        "https://example.com/contact",
        "Contact",
        "Email Address info@example.com Phone: +1 555 123 4567.",
    )

    result = exact_passage_fallback(
        "What is the CEO's personal phone number?",
        [source],
    )

    assert result.verified is False
    assert result.sources == []


def test_citationless_supported_claim_gets_citation_only_from_matching_passage() -> None:
    sources = [
        passage(
            SERVICES_URL,
            "Services",
            "Python is used for web development and desktop GUI applications.",
        ),
        passage(
            ABOUT_URL,
            "About",
            "The company supports local communities.",
        ),
    ]

    result = verify_generated_answer(
        "Python is used for web development.",
        sources,
    )

    assert result.verified is True
    assert result.answer == "Python is used for web development. [S1]"
    assert result.sources == [
        {"page_title": "Services", "page_url": SERVICES_URL}
    ]
