import asyncio

import pytest

from app.config import AppConfig
from app.services.model_service import ModelService
from app.utils.logging import get_logger


@pytest.mark.asyncio
async def test_model_service_degraded_raises():
    config = AppConfig()
    logger = get_logger("test")
    svc = ModelService(config, logger)
    # simulate degraded (no torch loaded)
    svc._has_torch = False
    svc.model = None
    svc.transforms = None

    with pytest.raises(RuntimeError):
        await svc.predict(b"not-an-image")
