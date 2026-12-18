"""URL tracking parameter cleaner.

Detects and removes tracking parameters from URLs for common platforms.
"""

import logging
import re
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

logger = logging.getLogger(__name__)

URL_PATTERN = re.compile(r'https?://[^\s<>"{}|\\^`\[\]]+(?<![.)])', re.IGNORECASE)

# Tracking params to strip from any domain
GENERIC_TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "dclid",
    "wbraid",
    "gbraid",
    "msclkid",
    "mc_cid",
    "mc_eid",
    "_ga",
    "_gl",
    "_hsenc",
    "_hsmi",
    "yclid",
}

# For these domains, keep ONLY the listed params (allowlist approach)
DOMAIN_PARAM_ALLOWLIST: dict[str, set[str]] = {
    "youtube.com": {"v", "t", "list", "index"},
    "m.youtube.com": {"v", "t", "list", "index"},
    "music.youtube.com": {"v", "t", "list", "index"},
    "youtu.be": {"v", "t", "list", "index"},
    "twitter.com": {"s"},
    "x.com": {"s"},
    "instagram.com": set(),
    "tiktok.com": set(),
}

# For these domains, strip these params in addition to the generic ones (blocklist approach)
DOMAIN_PARAM_BLOCKLIST: dict[str, set[str]] = {
    "amazon": {"tag", "ref", "ref_", "linkCode", "crid", "sprefix"},
    "facebook.com": {"mibextid", "paipv", "eav"},
    "reddit.com": {"share_id"},
}

# Prefixes for blocklist matching (e.g., pf_rd_*, pd_rd_*)
AMAZON_PARAM_PREFIXES = ("pf_rd_", "pd_rd_")


def _get_domain_key(hostname: str) -> str | None:
    """Get the matching domain key from allowlist/blocklist for a hostname."""
    # Strip www. prefix
    host = hostname.lower().removeprefix("www.")

    # Check allowlist first (exact match)
    if host in DOMAIN_PARAM_ALLOWLIST:
        return host

    # Check blocklist (exact or prefix match for amazon.*)
    if host in DOMAIN_PARAM_BLOCKLIST:
        return host

    for key in DOMAIN_PARAM_BLOCKLIST:
        if host.startswith(key + ".") or host.endswith("." + key):
            return key

    return None


def clean_url(url: str) -> str | None:
    """Clean tracking parameters from a URL.

    Returns the cleaned URL if it changed, or None if no cleaning was needed.
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        logger.warning("Skipping URL cleanup due to malformed host (ValueError)")
        return None
    if not parsed.query:
        return None

    hostname = parsed.hostname or ""
    domain_key = _get_domain_key(hostname)
    params = parse_qs(parsed.query, keep_blank_values=True)

    if domain_key in DOMAIN_PARAM_ALLOWLIST:
        # Allowlist: keep only specified params
        allowed = DOMAIN_PARAM_ALLOWLIST[domain_key]
        cleaned = {k: v for k, v in params.items() if k in allowed}
    else:
        # Blocklist: strip generic + domain-specific tracking params
        blocked = set(GENERIC_TRACKING_PARAMS)
        if domain_key and domain_key in DOMAIN_PARAM_BLOCKLIST:
            blocked |= DOMAIN_PARAM_BLOCKLIST[domain_key]

        def _is_blocked(param: str) -> bool:
            if param in blocked:
                return True
            # Amazon prefix matching
            if domain_key == "amazon":
                return any(param.startswith(p) for p in AMAZON_PARAM_PREFIXES)
            return False

        cleaned = {k: v for k, v in params.items() if not _is_blocked(k)}

    if cleaned == params:
        return None

    # Reconstruct URL
    query_string = urlencode(
        {k: v[0] if len(v) == 1 else v for k, v in cleaned.items()}, doseq=True
    )
    result = urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            parsed.params,
            query_string,
            parsed.fragment,
        )
    )
    return result


def clean_urls_in_text(text: str) -> list[tuple[str, str]]:
    """Find URLs in text and return (original, cleaned) pairs for those with tracking."""
    urls = URL_PATTERN.findall(text)
    seen = set()
    results = []

    for raw_url in urls:
        # Strip trailing angle bracket or punctuation
        url = raw_url.rstrip(">")
        if url in seen:
            continue
        seen.add(url)

        cleaned = clean_url(url)
        if cleaned:
            results.append((url, cleaned))

    return results
