import time
from datetime import datetime

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.dependencies import get_settings, setup_app
from app.middleware.correlation import CorrelationIdMiddleware
from app.middleware.metrics import RequestMetricsMiddleware
from app.middleware.ratelimit import RateLimitMiddleware
from app.middleware.security import SecurityHeadersMiddleware
from app.routers.health import router as health_router
from app.routers.inference import router as inference_router
from app.routers.statistics import router as statistics_router
from app.utils.logging import get_logger

app = FastAPI(title="Robovision Inference Server", version="0.1.0")

# Development CORS - tightened in later batches for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Metrics middleware should be registered early to capture all requests
app.add_middleware(RequestMetricsMiddleware)
# Correlation id middleware
app.add_middleware(CorrelationIdMiddleware)
# Security headers
app.add_middleware(SecurityHeadersMiddleware)

# Register rate limiter middleware if enabled
settings = get_settings()
if getattr(settings, "rate_limit_per_minute", 0) > 0:
    app.add_middleware(
        RateLimitMiddleware, calls_per_minute=settings.rate_limit_per_minute
    )

# Integrate Prometheus instrumentation (optional) - must be done before startup
try:
    from prometheus_client import Gauge, Histogram
    from prometheus_fastapi_instrumentator import Instrumentator

    instrumentator = Instrumentator()
    # register default instrumentation
    instrumentator.instrument(app)
    instrumentator.expose(app)
    app.state.instrumentator = instrumentator
    # create custom metrics: inference histogram and batch queue gauge
    try:
        inference_hist = Histogram(
            "robovision_inference_seconds",
            "Per-sample inference time seconds",
            ["model"],
        )
        batch_queue_gauge = Gauge(
            "robovision_batch_queue_length", "Batch queue length", ["model"]
        )
        app.state.instrumentator_metrics = {
            "inference_histogram": inference_hist,
            "batch_queue_gauge": batch_queue_gauge,
        }
    except Exception:
        app.state.instrumentator_metrics = None
except Exception:
    # will log this during startup when logger is available
    app.state.prometheus_failed = True


@app.on_event("startup")
async def on_startup() -> None:
    app.state.start_time = time.time()
    app.state.logger = get_logger("robovision.app")
    app.state.logger.info("application_start", extra={"component": "startup"})

    # Log prometheus setup result
    if hasattr(app.state, "prometheus_failed"):
        app.state.logger.exception("prometheus_instrumentation_failed")
    elif hasattr(app.state, "instrumentator"):
        app.state.logger.info("prometheus_enabled", extra={"component": "monitoring"})

    # initialize config and services (model, image, stats)
    await setup_app(app)

    # attach metrics to existing batch service (created by setup_app)
    try:
        metrics = getattr(app.state, "instrumentator_metrics", None)
        if metrics is not None:
            batch_service = getattr(app.state, "batch_service", None)
            if batch_service is not None:
                batch_service.metrics = metrics
    except Exception:
        # log but continue starting
        app.state.logger.exception("failed_to_attach_metrics_to_batch")


# include routers
app.include_router(inference_router)
app.include_router(statistics_router)
app.include_router(health_router)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger = getattr(request.app.state, "logger", get_logger("robovision.app"))
    corr_id = getattr(request.state, "correlation_id", None)
    logger.exception(
        "unhandled_exception",
        extra={"component": "exceptions", "correlation_id": corr_id},
    )
    body = {"detail": "Internal server error"}
    if corr_id:
        body["correlation_id"] = corr_id
    return JSONResponse(status_code=500, content=body)


@app.get("/health")
async def health() -> dict:
    """Health check endpoint returning service status and uptime."""
    now = time.time()
    uptime_seconds = int(now - getattr(app.state, "start_time", now))
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "uptime_seconds": uptime_seconds,
    }


@app.on_event("shutdown")
async def on_shutdown() -> None:
    logger = getattr(app.state, "logger", get_logger("robovision.app"))
    logger.info("application_shutting_down", extra={"component": "shutdown"})
    # stop batch service if present
    batch = getattr(app.state, "batch_service", None)
    if batch is not None:
        try:
            await batch.stop()
            logger.info("batch_service_stopped", extra={"component": "shutdown"})
        except Exception:
            logger.exception("failed_to_stop_batch_service")
