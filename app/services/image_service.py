"""Image processing utilities: validation and preprocessing helpers."""

from __future__ import annotations

import asyncio
import io
from typing import Tuple

from PIL import Image, UnidentifiedImageError

from app.config import AppConfig


class ImageService:
    """Handle image validation and simple preprocessing tasks."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    async def validate_image_bytes(self, image_bytes: bytes) -> Image.Image:
        """Validate bytes represent a supported image and return a PIL Image.

        Runs image IO in a thread to avoid blocking the event loop.
        """

        def _load() -> Image.Image:
            try:
                image = Image.open(io.BytesIO(image_bytes))
                image.verify()
                # reopen to obtain a usable Image after verify()
                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                return image
            except UnidentifiedImageError as exc:
                raise ValueError("Invalid image file") from exc

        # size check
        max_bytes = int(self.config.max_image_size_mb) * 1024 * 1024
        if len(image_bytes) > max_bytes:
            raise ValueError("Image exceeds maximum allowed size")

        return await asyncio.to_thread(_load)

    async def preprocess_for_model(
        self, image: Image.Image, size: Tuple[int, int] = (224, 224)
    ) -> bytes:
        """Simple preprocessing: resize and return raw bytes suitable for model input.

        Keep this function minimal; model-specific transforms should be added later.
        """

        def _proc() -> bytes:
            img = image.resize(size)
            buf = io.BytesIO()
            img.save(buf, format="JPEG")
            return buf.getvalue()

        return await asyncio.to_thread(_proc)
