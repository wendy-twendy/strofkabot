"""Tests for URL tracking parameter cleaner."""

import pytest

from strofkabot.url_cleaner import clean_url, clean_urls_in_text


class TestCleanUrl:
    """Tests for clean_url function."""

    def test_returns_none_for_url_without_tracking(self):
        assert clean_url("https://example.com/page") is None

    def test_returns_none_for_url_with_no_query_params(self):
        assert clean_url("https://example.com") is None

    def test_returns_none_for_url_with_only_clean_params(self):
        assert clean_url("https://example.com/page?id=123&name=foo") is None

    # Generic tracking params
    @pytest.mark.parametrize(
        "url,expected",
        [
            (
                "https://example.com/page?utm_source=twitter&utm_medium=social&id=123",
                "https://example.com/page?id=123",
            ),
            (
                "https://example.com/page?utm_campaign=spring&utm_term=shoes&utm_content=banner",
                "https://example.com/page",
            ),
            (
                "https://example.com/page?fbclid=abc123",
                "https://example.com/page",
            ),
            (
                "https://example.com/page?gclid=xyz&dclid=abc",
                "https://example.com/page",
            ),
            (
                "https://example.com/page?_ga=1.2.3&_gl=abc",
                "https://example.com/page",
            ),
            (
                "https://example.com/page?msclkid=abc&wbraid=def&gbraid=ghi",
                "https://example.com/page",
            ),
        ],
    )
    def test_strips_generic_tracking_params(self, url, expected):
        assert clean_url(url) == expected

    # YouTube
    @pytest.mark.parametrize(
        "url,expected",
        [
            (
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ&si=abc&pp=def",
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            ),
            (
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ&feature=shared",
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            ),
            (
                "https://youtu.be/dQw4w9WgXcQ?si=abc",
                "https://youtu.be/dQw4w9WgXcQ",
            ),
            (
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLrAXtmErZgOeiKm4sgNOknGvNjby9efdf&index=2&si=abc",
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLrAXtmErZgOeiKm4sgNOknGvNjby9efdf&index=2",
            ),
        ],
    )
    def test_youtube_keeps_essential_strips_tracking(self, url, expected):
        assert clean_url(url) == expected

    def test_youtube_no_tracking_returns_none(self):
        assert clean_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ") is None

    # Twitter/X
    @pytest.mark.parametrize(
        "url,expected",
        [
            (
                "https://x.com/user/status/123456?s=20&t=abc",
                "https://x.com/user/status/123456?s=20",
            ),
            (
                "https://twitter.com/user/status/123456?ref_src=twsrc",
                "https://twitter.com/user/status/123456",
            ),
        ],
    )
    def test_twitter_strips_tracking(self, url, expected):
        assert clean_url(url) == expected

    def test_twitter_no_tracking_returns_none(self):
        assert clean_url("https://x.com/user/status/123456") is None

    def test_twitter_s_param_only_returns_none(self):
        assert clean_url("https://x.com/user/status/123456?s=20") is None

    # Instagram
    def test_instagram_strips_igshid(self):
        url = "https://www.instagram.com/p/abc123/?igshid=xyz"
        assert clean_url(url) == "https://www.instagram.com/p/abc123/"

    def test_instagram_strips_igsh(self):
        url = "https://www.instagram.com/reel/abc123/?igsh=xyz"
        assert clean_url(url) == "https://www.instagram.com/reel/abc123/"

    # Facebook
    def test_facebook_strips_fbclid(self):
        url = "https://www.facebook.com/post/123?fbclid=abc&mibextid=def"
        assert clean_url(url) == "https://www.facebook.com/post/123"

    # Amazon
    def test_amazon_strips_tracking(self):
        url = "https://www.amazon.com/dp/B08N5WRWNW?tag=affiliate-20&ref=sr_1_1&psc=1&th=2"
        assert clean_url(url) == "https://www.amazon.com/dp/B08N5WRWNW?psc=1&th=2"

    def test_amazon_regional_domain(self):
        url = "https://www.amazon.co.uk/dp/B08N5WRWNW?tag=affiliate-20"
        assert clean_url(url) == "https://www.amazon.co.uk/dp/B08N5WRWNW"

    # TikTok
    def test_tiktok_strips_tracking(self):
        url = "https://www.tiktok.com/@user/video/123?_t=abc&_r=1&is_from_webapp=1"
        assert clean_url(url) == "https://www.tiktok.com/@user/video/123"

    # Reddit
    def test_reddit_strips_tracking(self):
        url = "https://www.reddit.com/r/python/comments/abc123?utm_source=share&share_id=xyz"
        assert clean_url(url) == "https://www.reddit.com/r/python/comments/abc123"

    # Fragment preservation
    def test_preserves_fragment(self):
        url = "https://example.com/page?utm_source=twitter#section"
        assert clean_url(url) == "https://example.com/page#section"

    # All tracking params stripped leaves clean URL
    def test_all_params_stripped(self):
        url = "https://example.com/page?utm_source=twitter&fbclid=abc"
        assert clean_url(url) == "https://example.com/page"


class TestCleanUrlsInText:
    """Tests for clean_urls_in_text function."""

    def test_no_urls_returns_empty(self):
        assert clean_urls_in_text("just some text") == []

    def test_clean_url_returns_empty(self):
        assert clean_urls_in_text("check https://example.com/page") == []

    def test_single_dirty_url(self):
        text = "check https://example.com/page?utm_source=twitter"
        result = clean_urls_in_text(text)
        assert len(result) == 1
        assert result[0] == (
            "https://example.com/page?utm_source=twitter",
            "https://example.com/page",
        )

    def test_multiple_dirty_urls(self):
        text = "link1: https://example.com?fbclid=abc link2: https://youtube.com/watch?v=123&si=xyz"
        result = clean_urls_in_text(text)
        assert len(result) == 2

    def test_mixed_clean_and_dirty(self):
        text = "clean: https://example.com/page dirty: https://example.com/other?utm_source=twitter"
        result = clean_urls_in_text(text)
        assert len(result) == 1
        assert result[0][0] == "https://example.com/other?utm_source=twitter"

    def test_url_in_angle_brackets(self):
        text = "check <https://example.com/page?utm_source=twitter>"
        result = clean_urls_in_text(text)
        assert len(result) == 1
        assert result[0][1] == "https://example.com/page"

    def test_deduplicates_urls(self):
        text = "https://example.com?fbclid=abc https://example.com?fbclid=abc"
        result = clean_urls_in_text(text)
        assert len(result) == 1


@pytest.mark.parametrize("host", ["m.youtube.com", "music.youtube.com"])
def test_mobile_youtube_preserves_playback_params(host):
    url = f"https://{host}/watch?v=123&t=30&si=track"
    assert clean_url(url) == f"https://{host}/watch?v=123&t=30"


def test_malformed_host_and_trailing_punctuation(caplog):
    assert clean_url("https://[broken?utm_source=secret") is None
    assert "secret" not in caplog.text
    url = "https://reddit.com/comments/test?share_id=xyz&context=3"
    assert clean_urls_in_text(f"({url}). {url}.") == [
        (url, "https://reddit.com/comments/test?context=3")
    ]
