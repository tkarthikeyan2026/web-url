from dataclasses import dataclass
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routes import api as api_routes
from app.services import crawler, url_utils
from app.services.extractor import extract_internal_links, extract_page_content
from app.services.llm.base import LLMConnectionError

client = TestClient(app)
PUBLIC_TEST_IP = "93.184.216.34"


@dataclass
class FakeResponse:
    status_code: int
    text: str
    headers: dict[str, str]
    url: str
    encoding: str = "utf-8"

    def iter_content(self, chunk_size: int) -> list[bytes]:
        return [self.text.encode(self.encoding)]

    def close(self) -> None:
        pass


def install_public_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_getaddrinfo(host: str, port: int, *, type: int) -> list[tuple]:
        return [
            (
                url_utils.socket.AF_INET,
                type,
                url_utils.socket.IPPROTO_TCP,
                "",
                (PUBLIC_TEST_IP, port),
            )
        ]

    monkeypatch.setattr(url_utils.socket, "getaddrinfo", fake_getaddrinfo)


def install_fake_site(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    pages: dict[str, str],
    *,
    max_pages: int = 20,
    robots_body: str | None = None,
    timeout_paths: set[str] | None = None,
) -> list[str]:
    monkeypatch.setenv("WEBMIND_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("WEBMIND_MAX_PAGES", str(max_pages))
    monkeypatch.setenv("WEBMIND_CRAWL_DELAY_SECONDS", "0")
    install_public_dns(monkeypatch)
    requested_urls: list[str] = []

    def fake_get(
        url: str,
        *,
        headers: dict[str, str],
        timeout: int,
        allow_redirects: bool,
        stream: bool,
    ) -> FakeResponse:
        requested_urls.append(url)
        path = urlsplit(url).path
        if path == "/robots.txt":
            if robots_body is not None:
                return FakeResponse(200, robots_body, {}, url)
            return FakeResponse(404, "", {}, url)
        if path in (timeout_paths or set()):
            raise crawler.requests.Timeout("mock timeout")
        html = pages.get(path)
        if html is None:
            return FakeResponse(404, "Not found", {"Content-Type": "text/html"}, url)
        return FakeResponse(200, html, {"Content-Type": "text/html"}, url)

    monkeypatch.setattr(crawler.requests, "get", fake_get)
    return requested_urls


def test_health_and_application_status_endpoints() -> None:
    health_response = client.get("/health")
    status_response = client.get("/api/status")

    assert health_response.status_code == 200
    assert health_response.json() == {"status": "ok"}
    assert status_response.json() == {
        "status": "running",
        "application": "WebMind AI",
        "phase": 7,
    }


def test_llm_status_endpoint_reports_provider_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_status = {
        "provider": "ollama",
        "model_name": "qwen2.5:1.5b",
        "connection_status": "connected",
        "available": True,
        "error": None,
    }
    monkeypatch.setattr(api_routes, "get_llm_status", lambda: expected_status)

    response = client.get("/api/llm/status")

    assert response.status_code == 200
    assert response.json() == expected_status


def test_answer_endpoint_returns_grounded_answer_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "job_id": "job-1",
        "question": "What services are provided?",
        "answer": "The website describes its services.",
        "answer_status": "answered",
        "sources": [
            {
                "page_title": "Services",
                "page_url": "https://example.com/services",
            }
        ],
        "retrieved_passages": 1,
        "model": "qwen2.5:1.5b",
    }
    monkeypatch.setattr(api_routes, "_load_existing_job", lambda _job_id: {})
    monkeypatch.setattr(
        api_routes,
        "answer_question",
        lambda _job_id, _question: payload,
    )

    response = client.post(
        "/api/answer/job-1",
        json={"question": "What services are provided?"},
    )

    assert response.status_code == 200
    assert response.json() == payload


def test_answer_endpoint_reports_unavailable_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api_routes, "_load_existing_job", lambda _job_id: {})

    def unavailable(_job_id: str, _question: str) -> dict:
        raise LLMConnectionError("Ollama is unavailable.")

    monkeypatch.setattr(api_routes, "answer_question", unavailable)

    response = client.post(
        "/api/answer/job-1",
        json={"question": "What services are provided?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Ollama is unavailable."


def test_answer_endpoint_validates_question_and_invalid_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api_routes, "load_job", lambda _job_id: None)
    blank_question = client.post("/api/answer/job-1", json={"question": "   "})
    missing_job = client.post(
        "/api/answer/invalid-job",
        json={"question": "A valid question"},
    )

    assert blank_question.status_code == 422
    assert missing_job.status_code == 404


@pytest.mark.parametrize(
    "website_url",
    [
        "ftp://example.com",
        "https://localhost",
        "http://127.0.0.1",
        "http://192.168.1.1",
        "https://service.internal",
        "https://user:password@example.com",
    ],
)
def test_analyze_rejects_unsupported_or_non_public_urls(website_url: str) -> None:
    response = client.post("/api/analyze", json={"url": website_url})

    assert response.status_code == 422


def test_public_destination_rejects_dns_resolving_to_private_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def private_dns(host: str, port: int, *, type: int) -> list[tuple]:
        return [
            (
                url_utils.socket.AF_INET,
                type,
                url_utils.socket.IPPROTO_TCP,
                "",
                ("10.0.0.5", port),
            )
        ]

    monkeypatch.setattr(url_utils.socket, "getaddrinfo", private_dns)

    with pytest.raises(url_utils.WebsiteURLValidationError, match="non-public"):
        url_utils.validate_public_destination("https://example.com")


def test_analyze_rejects_a_hostname_that_resolves_to_a_private_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def private_dns(host: str, port: int, *, type: int) -> list[tuple]:
        return [
            (
                url_utils.socket.AF_INET,
                type,
                url_utils.socket.IPPROTO_TCP,
                "",
                ("10.0.0.5", port),
            )
        ]

    monkeypatch.setattr(url_utils.socket, "getaddrinfo", private_dns)

    response = client.post("/api/analyze", json={"url": "https://example.com"})

    assert response.status_code == 422
    assert "non-public" in response.json()["detail"]


def test_text_extraction_removes_unhelpful_elements() -> None:
    html = """
      <html><head><title>Example Guide</title><script>hidden()</script></head>
      <body><nav>Navigation text</nav><main><h1>Welcome</h1>
      <p>Useful paragraph.</p><ul><li>Useful item</li></ul></main>
      <footer>Footer text</footer><style>.hidden{}</style></body></html>
    """

    extracted = extract_page_content(html)

    assert extracted == {
        "title": "Example Guide",
        "headings": ["Welcome"],
        "text": "Welcome\nUseful paragraph.\nUseful item",
    }


def test_internal_links_are_normalized_and_deduplicated() -> None:
    html = """
      <a href="/about">About</a>
      <a href="https://example.com/about#team">About team</a>
      <a href="//other.example/about">External</a>
      <a href="mailto:hello@example.com">Email</a>
      <a href="#section">Current section</a>
    """

    links = extract_internal_links(html, "https://example.com/", "example.com")

    assert links == ["https://example.com/about"]


def test_crawl_page_limit_and_api_responses(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    requested_urls = install_fake_site(
        monkeypatch,
        tmp_path,
        {
            "/": (
                "<title>Home</title><h1>Home</h1><p>Homepage content.</p>"
                '<a href="/about">About</a><a href="/about#team">Duplicate</a>'
                '<a href="/contact">Contact</a><a href="/more">More</a>'
            ),
            "/about": "<title>About</title><h1>About us</h1><p>About content.</p>",
            "/contact": "<title>Contact</title><p>Contact content.</p>",
            "/more": "<title>More</title><p>More content.</p>",
        },
        max_pages=2,
    )

    response = client.post(
        "/api/analyze",
        json={"url": "https://example.com"},
    )

    assert response.status_code == 202
    started = response.json()
    assert started["status"] == "queued"
    assert started["url"] == "https://example.com/"
    job_id = started["job_id"]

    status_response = client.get(f"/api/status/{job_id}")
    status_body = status_response.json()
    assert status_response.status_code == 200
    assert status_body["status"] == "completed"
    assert status_body["pages_discovered"] == 4
    assert status_body["pages_processed"] == 2
    assert status_body["progress"] == 100
    assert status_body["failed_pages"] == []

    page_list_response = client.get(f"/api/pages/{job_id}")
    page_list = page_list_response.json()["pages"]
    assert [page["title"] for page in page_list] == ["Home", "About"]
    assert len(
        [url for url in requested_urls if urlsplit(url).path != "/robots.txt"]
    ) == 2

    page_response = client.get(f"/api/pages/{job_id}/{page_list[0]['page_id']}")
    assert page_response.status_code == 200
    assert page_response.json()["text"] == "Home\nHomepage content."
    assert page_response.json()["url"] == "https://example.com/"
    assert page_response.json()["extracted_at"]


def test_failed_page_is_reported_without_failing_the_job(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    install_fake_site(
        monkeypatch,
        tmp_path,
        {
            "/": '<title>Home</title><p>Home content</p><a href="/missing">Missing</a>',
        },
    )

    started = client.post(
        "/api/analyze",
        json={"url": "https://example.com"},
    ).json()
    status_body = client.get(f"/api/status/{started['job_id']}").json()

    assert status_body["status"] == "completed_with_errors"
    assert status_body["pages_processed"] == 2
    assert status_body["failed_pages"] == [
        {
            "url": "https://example.com/missing",
            "error": "The website returned HTTP 404.",
        }
    ]


def test_robots_txt_disallow_is_respected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    requested_urls = install_fake_site(
        monkeypatch,
        tmp_path,
        {
            "/": '<title>Home</title><p>Home content</p><a href="/private">Private</a>',
            "/private": "<title>Private</title><p>Restricted content</p>",
        },
        robots_body="User-agent: *\nDisallow: /private",
    )

    started = client.post(
        "/api/analyze",
        json={"url": "https://example.com"},
    ).json()
    status_body = client.get(f"/api/status/{started['job_id']}").json()

    assert status_body["status"] == "completed_with_errors"
    assert status_body["failed_pages"] == [
        {
            "url": "https://example.com/private",
            "error": "Access denied by robots.txt.",
        }
    ]
    assert "https://example.com/private" not in requested_urls


def test_robots_txt_public_redirect_is_followed_and_rules_are_respected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    requested_urls = install_fake_site(
        monkeypatch,
        tmp_path,
        {
            "/": '<title>Home</title><p>Home content</p><a href="/private">Private</a>',
            "/private": "<title>Private</title><p>Restricted content</p>",
        },
    )
    original_get = crawler.requests.get

    def redirecting_get(
        url: str,
        *,
        headers: dict[str, str],
        timeout: int,
        allow_redirects: bool,
        stream: bool,
    ) -> FakeResponse:
        if url == "https://example.com/robots.txt":
            requested_urls.append(url)
            return FakeResponse(
                301,
                "",
                {"Location": "https://www.example.com/robots.txt"},
                url,
            )
        if url == "https://www.example.com/robots.txt":
            requested_urls.append(url)
            return FakeResponse(
                200,
                "User-agent: *\nDisallow: /private",
                {},
                url,
            )
        return original_get(
            url,
            headers=headers,
            timeout=timeout,
            allow_redirects=allow_redirects,
            stream=stream,
        )

    monkeypatch.setattr(crawler.requests, "get", redirecting_get)

    started = client.post(
        "/api/analyze",
        json={"url": "https://example.com"},
    ).json()
    status_body = client.get(f"/api/status/{started['job_id']}").json()
    pages_body = client.get(f"/api/pages/{started['job_id']}").json()

    assert status_body["status"] == "completed_with_errors"
    assert [page["url"] for page in pages_body["pages"]] == [
        "https://example.com/"
    ]
    assert status_body["failed_pages"] == [
        {
            "url": "https://example.com/private",
            "error": "Access denied by robots.txt.",
        }
    ]
    assert "https://www.example.com/robots.txt" in requested_urls
    assert "https://example.com/private" not in requested_urls


def test_robots_txt_redirect_to_private_destination_is_not_followed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    requested_urls = install_fake_site(
        monkeypatch,
        tmp_path,
        {"/": "<title>Home</title><p>Home content</p>"},
    )
    original_get = crawler.requests.get

    def redirecting_get(
        url: str,
        *,
        headers: dict[str, str],
        timeout: int,
        allow_redirects: bool,
        stream: bool,
    ) -> FakeResponse:
        if url == "https://example.com/robots.txt":
            requested_urls.append(url)
            return FakeResponse(
                302,
                "",
                {"Location": "http://127.0.0.1/robots.txt"},
                url,
            )
        return original_get(
            url,
            headers=headers,
            timeout=timeout,
            allow_redirects=allow_redirects,
            stream=stream,
        )

    monkeypatch.setattr(crawler.requests, "get", redirecting_get)

    started = client.post(
        "/api/analyze",
        json={"url": "https://example.com"},
    ).json()
    status_body = client.get(f"/api/status/{started['job_id']}").json()

    assert status_body["status"] == "failed"
    assert "http://127.0.0.1/robots.txt" not in requested_urls
    assert "https://example.com/" not in requested_urls


def test_request_timeout_is_reported_in_job_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    install_fake_site(
        monkeypatch,
        tmp_path,
        {},
        timeout_paths={"/"},
    )

    started = client.post(
        "/api/analyze",
        json={"url": "https://example.com"},
    ).json()
    status_body = client.get(f"/api/status/{started['job_id']}").json()

    assert status_body["status"] == "failed"
    assert status_body["failed_pages"] == [
        {"url": "https://example.com/", "error": "The page request timed out."}
    ]


def test_empty_page_content_is_reported_without_crashing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    install_fake_site(
        monkeypatch,
        tmp_path,
        {"/": "<title>Empty</title><nav>Navigation only</nav>"},
    )

    started = client.post(
        "/api/analyze",
        json={"url": "https://example.com"},
    ).json()
    status_body = client.get(f"/api/status/{started['job_id']}").json()
    page_list = client.get(f"/api/pages/{started['job_id']}").json()["pages"]

    assert status_body["status"] == "completed_with_errors"
    assert status_body["failed_pages"] == [
        {
            "url": "https://example.com/",
            "error": "No readable text was found on the page.",
        }
    ]
    assert page_list[0]["status"] == "empty"


def test_each_crawl_gets_a_separate_persistent_job_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    install_fake_site(
        monkeypatch,
        tmp_path,
        {"/": "<title>Home</title><p>Homepage content.</p>"},
    )

    first = client.post("/api/analyze", json={"url": "https://example.com"}).json()
    second = client.post("/api/analyze", json={"url": "https://example.com"}).json()

    assert first["job_id"] != second["job_id"]
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_invalid_job_and_page_identifiers_return_not_found() -> None:
    assert client.get("/api/status/not-a-uuid").status_code == 404
    assert client.get(f"/api/pages/{'0' * 32}").status_code == 404
