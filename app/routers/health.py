from datetime import datetime

from fastapi import APIRouter, Request

router = APIRouter(prefix="/v1")


@router.get("/ready")
async def readiness(request: Request) -> dict:
    """Readiness endpoint reporting model and batch readiness.

    Returns:
    - model_loaded: whether model service has loaded a model
    - model_name: optional model identifier
    - batch_queue_length: number of pending items in the batch queue
    - timestamp, uptime_seconds
    """
    app = request.app
    start_time = getattr(app.state, "start_time", None)
    uptime_seconds = 0
    if start_time is not None:
        uptime_seconds = int(datetime.utcnow().timestamp() - start_time)

    model_service = getattr(app.state, "model_service", None)
    batch_service = getattr(app.state, "batch_service", None)

    model_loaded = False
    model_name = None
    if (
        model_service is not None
        and getattr(model_service, "model", None) is not None
        and getattr(model_service, "_has_torch", False)
    ):
        model_loaded = True
        model_name = getattr(model_service, "model_name", None)

    queue_length = None
    if batch_service is not None:
        q = getattr(batch_service, "_queue", None)
        if q is not None:
            try:
                queue_length = q.qsize()
            except Exception:
                queue_length = None

    return {
        "ready": model_loaded,
        "model_loaded": model_loaded,
        "model_name": model_name,
        "batch_queue_length": queue_length,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "uptime_seconds": uptime_seconds,
    }


@router.get("/live")
async def liveness(request: Request) -> dict:
    """Liveness endpoint; basic heartbeat and uptime."""
    app = request.app
    start_time = getattr(app.state, "start_time", None)
    uptime_seconds = 0
    if start_time is not None:
        uptime_seconds = int(datetime.utcnow().timestamp() - start_time)

    return {
        "live": True,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "uptime_seconds": uptime_seconds,
    }
