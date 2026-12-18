"""Read web pages for the assistant's read_link tool; shared URL pattern.

The bot runs on a home server, so pages are only fetched from public internet
addresses: every hop (including redirects) must resolve to global IPs only.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import socket
from urllib.parse import urljoin, urlparse

import aiohttp
import trafilatura

logger = logging.getLogger(__name__)

# URL regex pattern - matches http/https URLs (also used by url_cleaner)
URL_PATTERN = re.compile(r'https?://[^\s<>"{}|\\^`\[\]]+', re.IGNORECASE)

# Sites whose pages have no readable article text.
SKIP_DOMAINS = {
    "discord.com",
    "discord.gg",
    "discordapp.com",
    "tenor.com",
    "giphy.com",
    "twitter.com",
    "x.com",
    "youtube.com",
    "youtu.be",
}

MAX_PAGE_BYTES = 3_000_000
MAX_REDIRECTS = 5
FETCH_TIMEOUT_SECONDS = 15
_TEXT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
_USER_AGENT = "Mozilla/5.0 (compatible; LlumiBot/2.0)"


class LinkError(Exception):
    """A page that can't or mustn't be read; the message is safe to show the model."""


def _skipped(host: str) -> bool:
    host = host.lower()
    return any(host == d or host.endswith("." + d) for d in SKIP_DOMAINS)


async def _check_public(host: str, port: int) -> None:
    try:
        addresses = [ipaddress.ip_address(host.strip("[]"))]
    except ValueError:
        loop = asyncio.get_running_loop()
        try:
            infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise LinkError("that site doesn't exist (DNS lookup failed)") from exc
        addresses = [ipaddress.ip_address(info[4][0].split("%")[0]) for info in infos]
    if not addresses or not all(a.is_global for a in addresses):
        raise LinkError("that address is not on the public internet")


async def fetch_page_text(url: str, max_chars: int = 6000) -> str:
    """Main text of a public web page, trimmed to max_chars. Raises LinkError."""
    timeout = aiohttp.ClientTimeout(total=FETCH_TIMEOUT_SECONDS)
    headers = {"User-Agent": _USER_AGENT}
    async with aiohttp.ClientSession(timeout=timeout, headers=headers) as session:
        current = url
        for _ in range(MAX_REDIRECTS + 1):
            parts = urlparse(current)
            if parts.scheme not in ("http", "https") or not parts.hostname:
                raise LinkError("only http(s) links can be read")
            if _skipped(parts.hostname):
                raise LinkError("pages from that site have no readable text")
            default_port = 443 if parts.scheme == "https" else 80
            await _check_public(parts.hostname, parts.port or default_port)
            async with session.get(current, allow_redirects=False) as response:
                if response.status in (301, 302, 303, 307, 308):
                    location = response.headers.get("Location")
                    if not location:
                        raise LinkError("the page redirects nowhere")
                    current = urljoin(current, location)
                    continue
                if response.status != 200:
                    raise LinkError(f"the site answered HTTP {response.status}")
                ctype = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
                if ctype and ctype not in _TEXT_TYPES:
                    raise LinkError(f"that link is a {ctype} file, not a page")
                chunks: list[bytes] = []
                size = 0
                async for chunk in response.content.iter_chunked(65536):
                    chunks.append(chunk)
                    size += len(chunk)
                    if size >= MAX_PAGE_BYTES:
                        break
                body = b"".join(chunks)[:MAX_PAGE_BYTES]
                try:
                    page = body.decode(response.charset or "utf-8", "replace")
                except LookupError:
                    page = body.decode("utf-8", "replace")
                break
        else:
            raise LinkError("too many redirects")

    if ctype == "text/plain":
        text = page
    else:
        text = await asyncio.to_thread(
            trafilatura.extract,
            page,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        )
    if not text or not text.strip():
        raise LinkError("no readable text on that page")
    text = text.strip()
    if len(text) > max_chars:
        text = text[:max_chars] + " [...]"
    return text
