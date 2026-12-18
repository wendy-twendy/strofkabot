"""Media helpers for the assistant (images, video frames) and Discord message splitting."""

from __future__ import annotations

import base64
import io
import logging
import tempfile
from pathlib import Path

import aiohttp
import imageio.v3 as iio
from PIL import Image

from strofkabot.image_processor import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS

logger = logging.getLogger(__name__)

MAX_IMAGE_SIZE_BYTES = 4 * 1024 * 1024  # 4MB
MAX_IMAGE_DIMENSION = 1280  # vision models downscale anyway; smaller = cheaper


def is_image_attachment(filename: str) -> bool:
    """Check if a filename is an image based on extension."""
    return Path(filename).suffix.lower() in IMAGE_EXTENSIONS


def is_video_attachment(filename: str) -> bool:
    """Check if a filename is a video based on extension."""
    return Path(filename).suffix.lower() in VIDEO_EXTENSIONS


async def extract_video_frames(url: str, filename: str) -> list[dict]:
    """Download video, extract 3 frames (first, middle, last), return as base64.

    Frames are extracted at 0%, 50%, 100% positions.
    Temporary files are deleted after processing.

    Args:
        url: URL to download the video from.
        filename: Original filename (for extension detection).

    Returns:
        List of {data: base64_string, mime_type: str} for each frame, or empty list if failed.
    """
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                if response.status != 200:
                    logger.warning("Failed to download video %s: HTTP %d", url, response.status)
                    return []

                video_bytes = await response.read()

        suffix = Path(filename).suffix.lower()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(video_bytes)
            tmp.flush()

            props = iio.improps(tmp.name, plugin="pyav")
            frame_count = props.n_images

            if frame_count < 1:
                logger.warning("Video has no frames: %s", filename)
                return []

            frame_indices = [0, frame_count // 2, frame_count - 1]
            frames = []

            for idx in frame_indices:
                try:
                    frame = iio.imread(tmp.name, index=idx, plugin="pyav")
                    image = Image.fromarray(frame)

                    if max(image.size) > MAX_IMAGE_DIMENSION:
                        ratio = MAX_IMAGE_DIMENSION / max(image.size)
                        new_size = (int(image.width * ratio), int(image.height * ratio))
                        image = image.resize(new_size, Image.Resampling.LANCZOS)

                    if image.mode in ("RGBA", "P"):
                        image = image.convert("RGB")

                    buffer = io.BytesIO()
                    image.save(buffer, format="JPEG", quality=85)
                    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")

                    frames.append(
                        {
                            "data": encoded,
                            "mime_type": "image/jpeg",
                        }
                    )
                except Exception:
                    logger.exception("Failed to extract frame %d from video: %s", idx, filename)

            logger.debug("Extracted %d frames from video: %s", len(frames), filename)
            return frames

    except Exception:
        logger.exception("Failed to process video: %s", url)
        return []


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
