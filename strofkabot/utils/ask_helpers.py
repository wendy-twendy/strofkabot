"""Image download helper for the assistant and Discord message splitting."""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

import aiohttp
from PIL import Image

from strofkabot.image_processor import IMAGE_EXTENSIONS

logger = logging.getLogger(__name__)

MAX_IMAGE_SIZE_BYTES = 4 * 1024 * 1024  # 4MB
MAX_IMAGE_DIMENSION = 1280  # vision models downscale anyway; smaller = cheaper


def is_image_attachment(filename: str) -> bool:
    """Check if a filename is an image based on extension."""
    return Path(filename).suffix.lower() in IMAGE_EXTENSIONS


async def download_and_encode_image(url: str, filename: str) -> dict | None:
    """Download an image and encode it as JPEG for the model.

    Args:
        url: URL to download the image from.
        filename: Original filename (for MIME type detection).

    Returns:
        Dict with {data: base64_string, mime_type: str} or None if failed.
    """
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                if response.status != 200:
                    logger.warning("Failed to download image %s: HTTP %d", url, response.status)
                    return None

                image_bytes = await response.read()

                if len(image_bytes) > MAX_IMAGE_SIZE_BYTES * 2:
                    logger.warning("Image too large, skipping: %d bytes", len(image_bytes))
                    return None

        image = Image.open(io.BytesIO(image_bytes))

        if max(image.size) > MAX_IMAGE_DIMENSION:
            ratio = MAX_IMAGE_DIMENSION / max(image.size)
            new_size = (int(image.width * ratio), int(image.height * ratio))
            image = image.resize(new_size, Image.Resampling.LANCZOS)

        if image.mode in ("RGBA", "P"):
            image = image.convert("RGB")

        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return {
            "data": encoded,
            "mime_type": "image/jpeg",
        }

    except Exception:
        logger.exception("Failed to process image: %s", url)
        return None


def split_response(text: str, max_length: int = 2000) -> list[str]:
    """Split a long response into multiple Discord-safe chunks.

    Attempts to split at natural boundaries (paragraphs, sentences).

    Args:
        text: The full response text.
        max_length: Maximum length per chunk (Discord limit is 2000).

    Returns:
        List of text chunks, each under max_length.
    """
    if len(text) <= max_length:
        return [text]

    chunks = []
    remaining = text

    while len(remaining) > max_length:
        split_point = max_length

        para_break = remaining.rfind("\n\n", 0, max_length)
        if para_break > max_length // 2:
            split_point = para_break + 2
        else:
            for punct in [". ", "! ", "? "]:
                sent_break = remaining.rfind(punct, 0, max_length)
                if sent_break > max_length // 2:
                    split_point = sent_break + len(punct)
                    break
            else:
                space = remaining.rfind(" ", 0, max_length)
                if space > max_length // 2:
                    split_point = space + 1

        chunks.append(remaining[:split_point].strip())
        remaining = remaining[split_point:].strip()

    if remaining:
        chunks.append(remaining)

    return chunks
