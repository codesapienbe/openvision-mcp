import time

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.utils.logging import get_logger


class RequestMetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        logger = get_logger("robovision.metrics")
        stats = getattr(request.app.state, "stats_service", None)
        start = time.time()
        try:
            response = await call_next(request)
            status = getattr(response, "status_code", 500)
            success = int(status) < 400
            elapsed_ms = (time.time() - start) * 1000.0
            if stats is not None:
                try:
                    stats.increment_request(success=success)
                    stats.record_inference_time(elapsed_ms)
                except Exception:
                    logger.exception("failed_to_record_metrics")
            return response
        except Exception as exc:
            if stats is not None:
                try:
                    stats.increment_request(success=False)
                except Exception:
                    logger.exception("failed_to_record_failure")
            logger.exception("unhandled_request_exception")
            raise
