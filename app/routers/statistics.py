from datetime import datetime

from fastapi import APIRouter, Depends

from app.dependencies import get_stats_service
from app.models.responses import StatsResponse
from app.utils.logging import get_logger

router = APIRouter(prefix="/v1")


@router.get("/statistics", response_model=StatsResponse)
async def statistics(stats_service=Depends(get_stats_service)) -> StatsResponse:
    """Return collected statistics and uptime."""
    logger = get_logger("robovision.stats")
    try:
        snapshot = stats_service.snapshot()
        uptime_seconds = int(getattr(stats_service, "_uptime_seconds", 0))
        # If application state provides uptime, prefer that in caller
        # The caller (router) may compute uptime from app.state; keep simple here
        return StatsResponse(
            uptime_seconds=uptime_seconds,
            total_requests=snapshot.get("total_requests", 0),
            successful_requests=snapshot.get("successful_requests", 0),
            failed_requests=snapshot.get("failed_requests", 0),
            average_inference_ms=snapshot.get("average_inference_ms", None),
        )
    except Exception as exc:
        logger.exception("failed_to_collect_statistics")
        raise
