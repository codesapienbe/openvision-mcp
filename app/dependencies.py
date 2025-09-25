"""FastAPI dependency providers and application setup helpers."""

from functools import lru_cache

from fastapi import FastAPI, Request

from app.config import AppConfig
from app.services.batch_service import BatchService
from app.services.cache_service import CacheService
from app.services.image_service import ImageService
from app.services.model_service import ModelService
from app.services.stats_service import StatsService
from app.utils.logging import get_logger


@lru_cache()
def get_settings() -> AppConfig:
    return AppConfig()


async def setup_app(app: FastAPI) -> None:
    """Instantiate and attach services to the FastAPI application state.

    This is intended to be called from the application's startup event.
    """
    settings = get_settings()
    logger = getattr(app.state, "logger", get_logger("robovision.app"))

    # validate critical configuration values
    try:
        if not (1 <= int(settings.port) <= 65535):
            raise ValueError(f"APP_PORT out of range: {settings.port}")
        if int(settings.batch_size) <= 0:
            raise ValueError(f"BATCH_SIZE must be > 0: {settings.batch_size}")
        if int(settings.max_image_size_mb) <= 0:
            raise ValueError(
                f"MAX_IMAGE_SIZE_MB must be > 0: {settings.max_image_size_mb}"
            )
        if int(settings.rate_limit_per_minute) < 0:
            raise ValueError(
                f"RATE_LIMIT_PER_MINUTE must be >= 0: {settings.rate_limit_per_minute}"
            )
    except Exception as exc:
        logger.exception("invalid_configuration", extra={"component": "startup"})
        raise

    app.state.config = settings
    app.state.cache_service = CacheService()
    app.state.model_service = ModelService(settings, logger)
    app.state.image_service = ImageService(settings)
    app.state.stats_service = StatsService()

    # initialize heavy resources (model loading) asynchronously
    await app.state.model_service.initialize()

    # create and start batch service (use config values)
    app.state.batch_service = BatchService(
        app.state.model_service,
        logger,
        batch_size=getattr(settings, "batch_size", 8),
        batch_timeout=getattr(settings, "batch_timeout", 0.05),
        topk=getattr(settings, "default_topk", 5),
    )
    await app.state.batch_service.start()


def get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


def get_image_service(request: Request) -> ImageService:
    return request.app.state.image_service


def get_stats_service(request: Request) -> StatsService:
    return request.app.state.stats_service


def get_cache_service(request: Request) -> CacheService:
    return request.app.state.cache_service


def get_batch_service(request: Request) -> BatchService:
    return request.app.state.batch_service
