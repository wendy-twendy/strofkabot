"""Tests for the assistant media helpers and message splitting."""


import pytest

from strofkabot.utils.ask_helpers import is_image_attachment, split_response


class TestSplitResponse:
    """Tests for response splitting."""

    def test_short_response_not_split(self):
        """Test that short responses are not split."""
        text = "Short response"
        chunks = split_response(text, max_length=2000)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_exact_length_not_split(self):
        """Test that text at exact max length is not split."""
        text = "A" * 2000
        chunks = split_response(text, max_length=2000)
        assert len(chunks) == 1

    def test_splits_at_paragraph_break(self):
        """Test splitting at paragraph boundaries."""
        text = "First paragraph." + " " * 50 + "\n\nSecond paragraph."
        chunks = split_response(text, max_length=60)
        assert len(chunks) >= 2
        assert "First paragraph." in chunks[0]

    def test_splits_at_sentence_break(self):
        """Test splitting at sentence boundaries when no paragraph break."""
        text = "First sentence. Second sentence. Third sentence."
        chunks = split_response(text, max_length=30)
        assert len(chunks) >= 2

    def test_preserves_all_content(self):
        """Test that all content is preserved after splitting."""
        text = "A" * 5000
        chunks = split_response(text, max_length=2000)
        total_length = sum(len(chunk) for chunk in chunks)
        assert total_length == len(text)

    def test_no_chunk_exceeds_max(self):
        """Test that no chunk exceeds max length."""
        text = "Word " * 1000
        chunks = split_response(text, max_length=100)
        for chunk in chunks:
            assert len(chunk) <= 100

    def test_handles_no_natural_breaks(self):
        """Test handling text with no natural break points."""
        text = "A" * 3000
        chunks = split_response(text, max_length=2000)
        assert len(chunks) == 2
        assert len(chunks[0]) == 2000
        assert len(chunks[1]) == 1000


class TestIsImageAttachment:
    """Tests for image detection."""

    @pytest.mark.parametrize(
        "filename,expected",
        [
            ("image.png", True),
            ("photo.jpg", True),
            ("pic.JPEG", True),
            ("pic.JPG", True),
            ("animation.gif", True),
            ("picture.webp", True),
            ("image.bmp", True),
            ("image.tiff", True),
            ("document.pdf", False),
            ("video.mp4", False),
            ("file.txt", False),
            ("archive.zip", False),
            ("music.mp3", False),
            ("noextension", False),
        ],
    )
    def test_image_detection(self, filename, expected):
        """Test various file extensions for image detection."""
        assert is_image_attachment(filename) == expected

    def test_case_insensitive(self):
        """Test that detection is case insensitive."""
        assert is_image_attachment("IMAGE.PNG") is True
        assert is_image_attachment("Photo.JpG") is True
        assert is_image_attachment("pic.GIF") is True


class TestDownloadAndEncodeImage:
    """Tests for download_and_encode_image function."""

    @pytest.mark.asyncio
    async def test_successful_download_and_encode(self):
        """Test successful image download and encoding."""
        import io
        from unittest.mock import AsyncMock, MagicMock, patch

        from PIL import Image

        from strofkabot.utils.ask_helpers import download_and_encode_image

        # Create a small test image
        img = Image.new("RGB", (100, 100), color="red")
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG")
        image_bytes = buffer.getvalue()

        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.read = AsyncMock(return_value=image_bytes)

        mock_session = MagicMock()
        mock_session.get = MagicMock(
            return_value=AsyncMock(__aenter__=AsyncMock(return_value=mock_response))
        )
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock()

        with patch("strofkabot.utils.ask_helpers.aiohttp.ClientSession", return_value=mock_session):
            result = await download_and_encode_image("http://example.com/image.jpg", "image.jpg")

        assert result is not None
        assert "data" in result
        assert result["mime_type"] == "image/jpeg"

    @pytest.mark.asyncio
    async def test_returns_none_on_http_error(self):
        """Test that HTTP errors return None."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from strofkabot.utils.ask_helpers import download_and_encode_image

        mock_response = AsyncMock()
        mock_response.status = 404

        mock_session = MagicMock()
        mock_session.get = MagicMock(
            return_value=AsyncMock(__aenter__=AsyncMock(return_value=mock_response))
        )
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock()

        with patch("strofkabot.utils.ask_helpers.aiohttp.ClientSession", return_value=mock_session):
            result = await download_and_encode_image("http://example.com/image.jpg", "image.jpg")

        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_on_oversized_image(self):
        """Test that oversized images return None."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from strofkabot.utils.ask_helpers import download_and_encode_image

        # Create image data larger than 8MB (2x the 4MB limit)
        large_image_bytes = b"x" * (9 * 1024 * 1024)

        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.read = AsyncMock(return_value=large_image_bytes)

        mock_session = MagicMock()
        mock_session.get = MagicMock(
            return_value=AsyncMock(__aenter__=AsyncMock(return_value=mock_response))
        )
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock()

        with patch("strofkabot.utils.ask_helpers.aiohttp.ClientSession", return_value=mock_session):
            result = await download_and_encode_image("http://example.com/large.jpg", "large.jpg")

        assert result is None

    @pytest.mark.asyncio
    async def test_resizes_large_dimension_images(self):
        """Test that images with large dimensions are resized."""
        import io
        from unittest.mock import AsyncMock, MagicMock, patch

        from PIL import Image

        from strofkabot.utils.ask_helpers import download_and_encode_image

        # Create a large image (3000x3000)
        img = Image.new("RGB", (3000, 3000), color="blue")
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=50)
        image_bytes = buffer.getvalue()

        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.read = AsyncMock(return_value=image_bytes)

        mock_session = MagicMock()
        mock_session.get = MagicMock(
            return_value=AsyncMock(__aenter__=AsyncMock(return_value=mock_response))
        )
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock()

        with patch("strofkabot.utils.ask_helpers.aiohttp.ClientSession", return_value=mock_session):
            result = await download_and_encode_image("http://example.com/large.jpg", "large.jpg")

        assert result is not None
        assert result["mime_type"] == "image/jpeg"

    @pytest.mark.asyncio
    async def test_converts_rgba_to_rgb(self):
        """Test that RGBA images are converted to RGB."""
        import io
        from unittest.mock import AsyncMock, MagicMock, patch

        from PIL import Image

        from strofkabot.utils.ask_helpers import download_and_encode_image

        # Create RGBA image
        img = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()

        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.read = AsyncMock(return_value=image_bytes)

        mock_session = MagicMock()
        mock_session.get = MagicMock(
            return_value=AsyncMock(__aenter__=AsyncMock(return_value=mock_response))
        )
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock()

        with patch("strofkabot.utils.ask_helpers.aiohttp.ClientSession", return_value=mock_session):
            result = await download_and_encode_image("http://example.com/image.png", "image.png")

        assert result is not None
        assert result["mime_type"] == "image/jpeg"

    @pytest.mark.asyncio
    async def test_returns_none_on_exception(self):
        """Test that exceptions return None."""
        from unittest.mock import patch

        from strofkabot.utils.ask_helpers import download_and_encode_image

        with patch("strofkabot.utils.ask_helpers.aiohttp.ClientSession") as mock_session_class:
            mock_session_class.side_effect = Exception("Connection error")

            result = await download_and_encode_image("http://example.com/image.jpg", "image.jpg")

        assert result is None
