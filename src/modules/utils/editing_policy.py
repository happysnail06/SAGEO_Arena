"""Manulife URL eligibility for later document editing."""

from collections.abc import Mapping
from urllib.parse import urlsplit


MANULIFE_DOMAINS = ("manulife.com", "manulife.com.hk", "manulife.com.mo")


def is_manulife_url(url: str) -> bool:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Editing eligibility requires an absolute HTTP(S) URL")
    hostname = parsed.hostname.lower().rstrip(".")
    return any(
        hostname == domain or hostname.endswith("." + domain)
        for domain in MANULIFE_DOMAINS
    )


def editable_manulife_urls(document: Mapping[str, object]) -> list[str]:
    primary = document.get("link")
    aliases = document.get("aliases", [])
    if not isinstance(primary, str) or not isinstance(aliases, list):
        raise ValueError("Document eligibility requires a link and an optional aliases list")
    urls = [primary]
    for alias in aliases:
        if not isinstance(alias, str):
            raise ValueError("Document URL aliases must be strings")
        if alias not in urls:
            urls.append(alias)
    return [url for url in urls if is_manulife_url(url)]


def require_manulife_document(document: Mapping[str, object]) -> None:
    if not editable_manulife_urls(document):
        raise ValueError(
            f"Document {document.get('_id')!r} is not eligible for Manulife content editing"
        )
