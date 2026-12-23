from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup

from app.services.url_utils import WebsiteURLValidationError, normalize_website_url


_CONTENT_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6", "p", "li")
_REMOVED_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "canvas",
    "nav",
    "footer",
    "aside",
    "form",
    "header",
)


def extract_page_content(html: str) -> dict[str, str | list[str]]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""

    for element in soup(_REMOVED_TAGS):
        element.decompose()

    headings: list[str] = []
    content: list[str] = []
    seen_content: set[str] = set()
    for element in soup(_CONTENT_TAGS):
        text = " ".join(element.stripped_strings)
        if not text:
            continue
        if element.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            headings.append(text)
        if text not in seen_content:
            content.append(text)
            seen_content.add(text)

    return {
        "title": title,
        "headings": headings,
        "text": "\n".join(content),
    }


def extract_internal_links(html: str, page_url: str, site_hostname: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links: list[str] = []
    seen_links: set[str] = set()

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith("#"):
            continue
        try:
            candidate = normalize_website_url(urljoin(page_url, href))
        except (WebsiteURLValidationError, ValueError):
            continue

        if urlsplit(candidate).hostname != site_hostname:
            continue
        if candidate not in seen_links:
            seen_links.add(candidate)
            links.append(candidate)

    return links
