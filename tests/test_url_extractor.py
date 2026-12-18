"""Link reading: public pages only, redirects checked, size and type limits."""

from __future__ import annotations

import ipaddress

import pytest
from aiohttp import web

from strofkabot import url_extractor
from strofkabot.url_extractor import URL_PATTERN, LinkError, fetch_page_text

ARTICLE = (
    "<html><head><title>T</title></head><body><article><h1>Big news</h1>"
    + "".join(
        f"<p>Paragraph {i} about the byrek festival in Tirana, quite long text.</p>"
        for i in range(30)
    )
    + "</article></body></html>"
)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://localhost:8080/admin",
        "http://10.0.0.5/",
        "http://192.168.1.1/",
        "http://100.64.0.1/",  # tailnet (CGNAT) addresses are not public
        "http://[::1]/",
        "http://169.254.169.254/latest/meta-data",
    ],
)
async def test_private_addresses_refused(url):
    with pytest.raises(LinkError, match="public internet"):
        await fetch_page_text(url)


@pytest.mark.parametrize(
    "url,reason",
    [
        ("ftp://example.com/file", "http"),
        ("https://www.youtube.com/watch?v=x", "no readable text"),
        ("https://x.com/someone/status/1", "no readable text"),
    ],
)
async def test_unreadable_links(url, reason):
    with pytest.raises(LinkError, match=reason):
        await fetch_page_text(url)


def test_url_pattern_still_shared():
    assert URL_PATTERN.findall("see https://a.com/x?y=1 and http://b.org") == [
        "https://a.com/x?y=1",
        "http://b.org",
    ]


@pytest.fixture
async def site():
    async def article(request):
        return web.Response(text=ARTICLE, content_type="text/html")

    async def plain(request):
        return web.Response(text="just text " * 2000, content_type="text/plain")

    async def pdf(request):
        return web.Response(body=b"%PDF-1.7", content_type="application/pdf")

    async def to_private(request):
        raise web.HTTPFound("http://10.1.2.3/secret")

    async def to_article(request):
        raise web.HTTPFound("/article")

    async def missing(request):
        return web.Response(status=404)

    app = web.Application()
    app.add_routes(
        [
            web.get("/article", article),
            web.get("/plain", plain),
            web.get("/pdf", pdf),
            web.get("/to-private", to_private),
            web.get("/to-article", to_article),
            web.get("/missing", missing),
        ]
    )
    runner = web.AppRunner(app)
    await runner.setup()
    tcp = web.TCPSite(runner, "127.0.0.1", 0)
    await tcp.start()
    port = tcp._server.sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    await runner.cleanup()


@pytest.fixture
def allow_loopback(monkeypatch):
    """Treat the local test server as public; everything else keeps the real check."""
    real = url_extractor._check_public

    async def check(host, port):
        if host == "127.0.0.1":
            return
        await real(host, port)

    monkeypatch.setattr(url_extractor, "_check_public", check)
    assert not ipaddress.ip_address("127.0.0.1").is_global


async def test_reads_article(site, allow_loopback):
    text = await fetch_page_text(f"{site}/article", max_chars=500)
    assert "byrek festival" in text
    assert len(text) <= 506 and text.endswith("[...]")


async def test_follows_safe_redirect(site, allow_loopback):
    assert "byrek festival" in await fetch_page_text(f"{site}/to-article")


async def test_redirect_to_private_address_refused(site, allow_loopback):
    with pytest.raises(LinkError, match="public internet"):
        await fetch_page_text(f"{site}/to-private")


async def test_plain_text_and_wrong_types(site, allow_loopback):
    assert (await fetch_page_text(f"{site}/plain", max_chars=50)).startswith("just text")
    with pytest.raises(LinkError, match="application/pdf"):
        await fetch_page_text(f"{site}/pdf")
    with pytest.raises(LinkError, match="HTTP 404"):
        await fetch_page_text(f"{site}/missing")
