import logging
import os
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import requests

from app.services.extractor import extract_internal_links, extract_page_content
from app.services.storage import load_job, save_job
from app.services.url_utils import (
    WebsiteURLValidationError,
    normalize_website_url,
    validate_public_destination,
)

logger = logging.getLogger(__name__)
USER_AGENT = "WebMindAI-WebsiteCrawler/1.0 (respects robots.txt)"
REQUEST_TIMEOUT_SECONDS = 8
MAX_REDIRECTS = 5
MAX_ROBOTS_REDIRECTS = 5
MAX_PAGE_BYTES = 2 * 1024 * 1024
MAX_ROBOTS_BYTES = 512 * 1024


class CrawlPageError(Exception):
    pass


def _read_response_text(response: requests.Response, max_bytes: int) -> str:
    content_length = response.headers.get("Content-Length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                raise CrawlPageError("The response exceeded the size limit.")
        except ValueError as exc:
            raise CrawlPageError("The response had an invalid content length.") from exc

    content: list[bytes] = []
    total_bytes = 0
    for chunk in response.iter_content(chunk_size=64 * 1024):
        if not chunk:
            continue
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise CrawlPageError("The response exceeded the size limit.")
        content.append(chunk)
    encoding = response.encoding or "utf-8"
    return b"".join(content).decode(encoding, errors="replace")


class RequestPacer:
    def __init__(self, delay_seconds: float) -> None:
        self.delay_seconds = delay_seconds
        self._last_request_at: float | None = None

    def set_minimum_delay(self, delay_seconds: float) -> None:
        self.delay_seconds = max(self.delay_seconds, delay_seconds)

    def wait(self) -> None:
        if self._last_request_at is not None:
            elapsed = time.monotonic() - self._last_request_at
            time.sleep(max(0.0, self.delay_seconds - elapsed))
        self._last_request_at = time.monotonic()


class RobotsPolicy:
    def __init__(self, request_pacer: RequestPacer) -> None:
        self._policies: dict[str, RobotFileParser] = {}
        self._request_pacer = request_pacer

    def allows(self, page_url: str) -> bool:
        parts = urlsplit(page_url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._policies:
            self._policies[origin] = self._load_policy(origin)
        policy = self._policies[origin]
        crawl_delay = policy.crawl_delay(USER_AGENT) or 0
        request_rate = policy.request_rate(USER_AGENT)
        if request_rate and request_rate.requests > 0:
            crawl_delay = max(
                crawl_delay,
                request_rate.seconds / request_rate.requests,
            )
        self._request_pacer.set_minimum_delay(crawl_delay)
        return policy.can_fetch(USER_AGENT, page_url)

    def _load_policy(self, origin: str) -> RobotFileParser:
        parser = RobotFileParser()
        robots_url = f"{origin}/robots.txt"

        def deny_crawl() -> RobotFileParser:
            parser.parse(["User-agent: *", "Disallow: /"])
            return parser

        for redirect_number in range(MAX_ROBOTS_REDIRECTS + 1):
            try:
                safe_robots_url = validate_public_destination(robots_url)
                self._request_pacer.wait()
                response = requests.get(
                    safe_robots_url,
                    headers={"User-Agent": USER_AGENT},
                    timeout=REQUEST_TIMEOUT_SECONDS,
                    allow_redirects=False,
                    stream=True,
                )
            except (requests.RequestException, WebsiteURLValidationError):
                logger.info("Could not verify robots.txt for %s; denying crawl access", origin)
                return deny_crawl()

            if response.status_code in {301, 302, 303, 307, 308}:
                location = response.headers.get("Location")
                response.close()
                if not location or redirect_number == MAX_ROBOTS_REDIRECTS:
                    logger.info("robots.txt redirect limit reached for %s; denying crawl access", origin)
                    return deny_crawl()
                try:
                    robots_url = normalize_website_url(
                        urljoin(safe_robots_url, location)
                    )
                except WebsiteURLValidationError:
                    logger.info("Invalid robots.txt redirect for %s; denying crawl access", origin)
                    return deny_crawl()
                continue

            try:
                if response.status_code in {404, 410}:
                    parser.parse([])
                elif 200 <= response.status_code < 300:
                    parser.parse(
                        _read_response_text(response, MAX_ROBOTS_BYTES).splitlines()
                    )
                else:
                    logger.info(
                        "robots.txt returned status %s for %s; denying crawl access",
                        response.status_code,
                        origin,
                    )
                    return deny_crawl()
            except (CrawlPageError, requests.RequestException):
                logger.info("Could not read robots.txt for %s; denying crawl access", origin)
                return deny_crawl()
            finally:
                response.close()
            return parser

        return deny_crawl()


def crawler_settings() -> tuple[int, float]:
    try:
        max_pages = int(os.getenv("WEBMIND_MAX_PAGES", "20"))
        delay_seconds = float(os.getenv("WEBMIND_CRAWL_DELAY_SECONDS", "0.5"))
    except ValueError as exc:
        raise ValueError("Crawler page limit and delay settings must be numeric.") from exc

    if not 1 <= max_pages <= 20:
        raise ValueError("WEBMIND_MAX_PAGES must be between 1 and 20.")
    if not 0 <= delay_seconds <= 10:
        raise ValueError("WEBMIND_CRAWL_DELAY_SECONDS must be between 0 and 10.")
    return max_pages, delay_seconds


def _fetch_html(
    page_url: str,
    site_hostname: str,
    robots: RobotsPolicy,
    request_pacer: RequestPacer,
) -> tuple[str, str]:
    current_url = page_url

    for redirect_number in range(MAX_REDIRECTS + 1):
        try:
            current_url = validate_public_destination(current_url)
        except WebsiteURLValidationError as exc:
            raise CrawlPageError(str(exc)) from exc

        if urlsplit(current_url).hostname != site_hostname:
            raise CrawlPageError("Redirected outside the submitted website domain.")
        if not robots.allows(current_url):
            raise CrawlPageError("Access denied by robots.txt.")

        try:
            request_pacer.wait()
            response = requests.get(
                current_url,
                headers={"User-Agent": USER_AGENT},
                timeout=REQUEST_TIMEOUT_SECONDS,
                allow_redirects=False,
                stream=True,
            )
        except requests.Timeout as exc:
            raise CrawlPageError("The page request timed out.") from exc
        except requests.RequestException as exc:
            raise CrawlPageError("The page could not be fetched.") from exc

        if response.status_code in {301, 302, 303, 307, 308}:
            location = response.headers.get("Location")
            response.close()
            if not location or redirect_number == MAX_REDIRECTS:
                raise CrawlPageError("The page exceeded the redirect limit.")
            try:
                next_url = normalize_website_url(urljoin(current_url, location))
            except WebsiteURLValidationError as exc:
                raise CrawlPageError(str(exc)) from exc
            if urlsplit(next_url).hostname != site_hostname:
                raise CrawlPageError("Redirected outside the submitted website domain.")
            current_url = next_url
            continue

        if response.status_code in {401, 403, 429}:
            response.close()
            raise CrawlPageError(
                f"Access was restricted by the website (HTTP {response.status_code})."
            )
        if response.status_code >= 400:
            response.close()
            raise CrawlPageError(f"The website returned HTTP {response.status_code}.")

        content_type = response.headers.get("Content-Type", "").split(";", maxsplit=1)[0]
        if content_type and content_type.lower() not in {
            "text/html",
            "application/xhtml+xml",
        }:
            response.close()
            raise CrawlPageError("The page is not HTML content.")
        try:
            return _read_response_text(response, MAX_PAGE_BYTES), current_url
        finally:
            response.close()

    raise CrawlPageError("The page exceeded the redirect limit.")


def crawl_website(
    website_url: str,
    on_progress: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    max_pages, delay_seconds = crawler_settings()
    start_url = normalize_website_url(website_url)
    site_hostname = urlsplit(start_url).hostname
    if site_hostname is None:
        raise WebsiteURLValidationError("The website URL must include a hostname.")

    queue: deque[str] = deque([start_url])
    scheduled_urls = {start_url}
    discovered_urls = {start_url}
    visited_urls: set[str] = set()
    extracted_pages: list[dict[str, Any]] = []
    failed_pages: list[dict[str, str]] = []
    pages_processed = 0
    current_url: str | None = None
    request_pacer = RequestPacer(delay_seconds)
    robots = RobotsPolicy(request_pacer)

    def report(status: str = "running") -> None:
        progress = (
            100.0
            if status in {"completed", "completed_with_errors", "failed"}
            else round(min(pages_processed / max_pages * 100, 99.0), 1)
        )
        on_progress(
            {
                "status": status,
                "pages_discovered": len(discovered_urls),
                "pages_processed": pages_processed,
                "failed_pages": list(failed_pages),
                "pages": list(extracted_pages),
                "current_url": current_url,
                "progress": progress,
            }
        )

    report()
    while queue and pages_processed < max_pages:
        page_url = queue.popleft()
        if page_url in visited_urls:
            continue
        current_url = page_url
        visited_urls.add(page_url)
        report()
        try:
            html, final_url = _fetch_html(
                page_url, site_hostname, robots, request_pacer
            )
            page_content = extract_page_content(html)
            extracted_at = datetime.now(timezone.utc).isoformat()
            page_id = uuid.uuid4().hex
            page_status = "processed" if page_content["text"] else "empty"
            page = {
                "page_id": page_id,
                "url": final_url,
                "title": page_content["title"] or "Untitled page",
                "headings": page_content["headings"],
                "text": page_content["text"],
                "extracted_at": extracted_at,
                "status": page_status,
            }
            extracted_pages.append(page)
            if page_status == "empty":
                failed_pages.append(
                    {"url": final_url, "error": "No readable text was found on the page."}
                )
            for internal_url in extract_internal_links(html, final_url, site_hostname):
                if internal_url in discovered_urls:
                    continue
                discovered_urls.add(internal_url)
                if len(scheduled_urls) < max_pages:
                    scheduled_urls.add(internal_url)
                    queue.append(internal_url)
        except CrawlPageError as exc:
            failed_pages.append({"url": page_url, "error": str(exc)})
        except Exception:
            logger.exception("Could not process page %s", page_url)
            failed_pages.append(
                {"url": page_url, "error": "The page could not be processed."}
            )

        pages_processed += 1
        current_url = None
        report()

    if not extracted_pages:
        final_status = "failed"
    elif failed_pages:
        final_status = "completed_with_errors"
    else:
        final_status = "completed"
    report(final_status)
    return {
        "status": final_status,
        "pages_discovered": len(discovered_urls),
        "pages_processed": pages_processed,
        "failed_pages": failed_pages,
        "pages": extracted_pages,
        "current_url": None,
        "progress": 100.0,
    }


def run_crawl_job(job_id: str, website_url: str) -> None:
    job = load_job(job_id)
    if job is None:
        logger.error("Could not start crawl for missing job %s", job_id)
        return

    job["status"] = "running"
    job["updated_at"] = datetime.now(timezone.utc).isoformat()
    save_job(job)

    def update_job(update: dict[str, Any]) -> None:
        job.update(update)
        job["updated_at"] = datetime.now(timezone.utc).isoformat()
        save_job(job)

    try:
        crawl_website(website_url, update_job)
    except WebsiteURLValidationError as exc:
        logger.warning("Crawl job %s rejected an unsafe destination: %s", job_id, exc)
        update_job(
            {
                "status": "failed",
                "current_url": None,
                "error": str(exc),
                "progress": 100.0,
            }
        )
    except ValueError as exc:
        logger.error("Crawl job %s has invalid configuration: %s", job_id, exc)
        update_job(
            {
                "status": "failed",
                "current_url": None,
                "error": str(exc),
                "progress": 100.0,
            }
        )
    except Exception:
        logger.exception("Unexpected crawler failure for job %s", job_id)
        update_job(
            {
                "status": "failed",
                "current_url": None,
                "error": "The crawl failed unexpectedly. Please try again.",
                "progress": 100.0,
            }
        )
