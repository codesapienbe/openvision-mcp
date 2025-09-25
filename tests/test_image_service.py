import asyncio
import io

import pytest
from PIL import Image

from app.config import AppConfig
from app.services.image_service import ImageService


@pytest.mark.asyncio
async def test_validate_image_bytes_success():
    config = AppConfig()
    svc = ImageService(config)

    img = Image.new("RGB", (10, 10), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    data = buf.getvalue()

    image = await svc.validate_image_bytes(data)
    assert image.size == (10, 10)


@pytest.mark.asyncio
async def test_validate_image_too_large():
    config = AppConfig()
    # set max size to 0 bytes to force size error
    config.max_image_size_mb = 0
    svc = ImageService(config)

    img = Image.new("RGB", (10, 10), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    data = buf.getvalue()

    with pytest.raises(ValueError):
        await svc.validate_image_bytes(data)
