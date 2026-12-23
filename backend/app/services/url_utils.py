import ipaddress
import socket
from urllib.parse import SplitResult, urlsplit, urlunsplit


class WebsiteURLValidationError(ValueError):
    pass


_BLOCKED_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".intranet",
    ".lan",
    ".home",
    ".corp",
    ".test",
    ".invalid",
)


def _parse_website_url(value: str) -> tuple[SplitResult, str, int]:
    if not value or "\\" in value or any(ord(char) < 32 for char in value):
        raise WebsiteURLValidationError("Enter a valid public HTTP or HTTPS URL.")

    try:
        parsed = urlsplit(value.strip())
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise WebsiteURLValidationError("Enter a valid public HTTP or HTTPS URL.") from exc

    if parsed.scheme.lower() not in {"http", "https"} or not hostname:
        raise WebsiteURLValidationError("Only HTTP and HTTPS website URLs are supported.")
    if parsed.username is not None or parsed.password is not None:
        raise WebsiteURLValidationError("Website URLs must not contain credentials.")
    if port not in {None, 80, 443}:
        raise WebsiteURLValidationError("Only standard HTTP and HTTPS ports are supported.")

    try:
        hostname = hostname.rstrip(".").encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise WebsiteURLValidationError("Enter a valid website hostname.") from exc
    if not hostname or hostname == "localhost" or hostname.endswith(_BLOCKED_HOST_SUFFIXES):
        raise WebsiteURLValidationError("Local and internal hostnames are not allowed.")

    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        if "." not in hostname:
            raise WebsiteURLValidationError("Local and internal hostnames are not allowed.")
    else:
        if not address.is_global:
            raise WebsiteURLValidationError("Private and non-public IP addresses are not allowed.")

    return parsed, hostname, port or (443 if parsed.scheme.lower() == "https" else 80)


def normalize_website_url(value: str) -> str:
    parsed, hostname, port = _parse_website_url(value)
    scheme = parsed.scheme.lower()
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        rendered_host = hostname
    else:
        rendered_host = f"[{hostname}]" if address.version == 6 else hostname

    default_port = 443 if scheme == "https" else 80
    netloc = rendered_host if port == default_port else f"{rendered_host}:{port}"
    return urlunsplit((scheme, netloc, parsed.path or "/", parsed.query, ""))


def validate_public_destination(value: str) -> str:
    normalized_url = normalize_website_url(value)
    _, hostname, port = _parse_website_url(normalized_url)

    try:
        resolved_addresses = socket.getaddrinfo(
            hostname,
            port,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise WebsiteURLValidationError(
            "The website hostname could not be resolved."
        ) from exc

    if not resolved_addresses:
        raise WebsiteURLValidationError("The website hostname has no public address.")

    for address_info in resolved_addresses:
        address_text = address_info[4][0].split("%", maxsplit=1)[0]
        try:
            address = ipaddress.ip_address(address_text)
        except ValueError as exc:
            raise WebsiteURLValidationError(
                "The website hostname did not resolve to a valid IP address."
            ) from exc
        if not address.is_global:
            raise WebsiteURLValidationError(
                "Private and non-public IP addresses are not allowed."
            )

    return normalized_url
