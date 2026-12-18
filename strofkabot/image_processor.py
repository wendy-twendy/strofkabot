"""Image processing utilities for downloading and compressing Discord attachments."""

import asyncio
import io
import logging
from pathlib import Path

import aiohttp
from PIL import Image

from strofkabot.config import (
    IMAGE_MAX_SIZE_BYTES,
    IMAGE_QUALITY_MIN,
    IMAGE_QUALITY_START,
)

logger = logging.getLogger(__name__)

MAX_SIDE = 1280
MAX_GIF_BYTES = 8 * 1024 * 1024

VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".avi", ".mkv", ".wmv", ".flv"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".wma"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tiff"}


class ImageProcessor:
    """Handles image downloading, compression, and file type detection."""

    @staticmethod
    def is_video(filename: str) -> bool:
        """Check if file is a video based on extension."""
        return Path(filename).suffix.lower() in VIDEO_EXTENSIONS

    @staticmethod
    def is_audio(filename: str) -> bool:
        """Check if file is audio based on extension."""
        return Path(filename).suffix.lower() in AUDIO_EXTENSIONS

    @staticmethod
    def is_image(filename: str) -> bool:
        """Check if file is an image based on extension."""
        return Path(filename).suffix.lower() in IMAGE_EXTENSIONS

    async def process_attachment(
        self,
        url: str,
        attachment_id: int,
        filename: str,
        output_dir: Path,
    ) -> tuple[Path | None, int | None]:
        """
        Download and compress an image attachment.

        Args:
            url: URL to download the attachment from
            attachment_id: Discord attachment ID
            filename: Original filename
            output_dir: Directory to save the compressed image

        Returns:
            Tuple of (output_path, file_size) or (None, None) if failed
        """
        if not self.is_image(filename):
            logger.debug("Skipping non-image attachment id=%d", attachment_id)
            return None, None

        try:
            is_gif = filename.lower().endswith(".gif")
            image_data = await self._download(url, attachment_id, is_gif)
            if image_data is None:
                return None, None

            output_dir.mkdir(parents=True, exist_ok=True)

            if is_gif:
                if len(image_data) > MAX_GIF_BYTES:
                    logger.warning(
                        "Skipping oversized GIF id=%d size=%d bytes", attachment_id, len(image_data)
                    )
                    return None, None
                output_path = output_dir / f"{attachment_id}.gif"
                output_path.write_bytes(image_data)
                file_size = len(image_data)
                logger.debug("Saved GIF without compression: %s (%d bytes)", output_path, file_size)
                return output_path, file_size

            compressed_data = await asyncio.to_thread(
                self._compress_image, image_data, attachment_id
            )
            if compressed_data is None:
                return None, None

            output_path = output_dir / f"{attachment_id}.jpg"
            output_path.write_bytes(compressed_data)
            file_size = len(compressed_data)
            logger.debug("Saved compressed image: %s (%d bytes)", output_path, file_size)
            return output_path, file_size

        except Exception as error:
            logger.error(
                "Processing attachment id=%d failed (%s)", attachment_id, type(error).__name__
            )
            return None, None

    async def _download(
        self, url: str, attachment_id: int | None = None, is_gif=False
    ) -> bytes | None:
        """Download without logging signed CDN URLs."""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as response:
                    if response.status != 200:
                        logger.warning(
                            "Download failed id=%s HTTP %d", attachment_id, response.status
                        )
                        return None
                    if is_gif:
                        if response.content_length and response.content_length > MAX_GIF_BYTES:
                            logger.warning(
                                "Skipping oversized GIF id=%s size=%d bytes",
                                attachment_id,
                                response.content_length,
                            )
                            return None
                        data = bytearray()
                        async for chunk in response.content.iter_chunked(65536):
                            data.extend(chunk)
                            if len(data) > MAX_GIF_BYTES:
                                break
                        return bytes(data)
                    return await response.read()
        except Exception as error:
            logger.error("Download failed id=%s (%s)", attachment_id, type(error).__name__)
            return None

    def _compress_image(self, image_data: bytes, attachment_id: int | None = None) -> bytes | None:
        try:
            with Image.open(io.BytesIO(image_data)) as image:
                return encode_image(image)
        except Exception as error:
            logger.error(
                "Compressing attachment id=%s failed (%s)", attachment_id, type(error).__name__
            )
            return None


def encode_image(image: Image.Image, *, preserve_png: bool = False) -> bytes:
    """Resize in place and encode, retaining PNG transparency for existing .png files."""
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    if preserve_png:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()

    if image.mode != "RGB":
        image = image.convert("RGB")
    for quality in range(IMAGE_QUALITY_START, IMAGE_QUALITY_MIN - 1, -10):
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True)
        if buffer.tell() <= IMAGE_MAX_SIZE_BYTES:
            break
    return buffer.getvalue()
