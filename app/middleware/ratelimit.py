import threading
import time

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from starlette.status import HTTP_429_TOO_MANY_REQUESTS

from app.utils.logging import get_logger


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Simple in-memory token-bucket rate limiter keyed by client IP.

    Note: This implementation is best-effort and suitable for single-instance
    deployments or as a development safeguard. Use a distributed rate limiter
    (Redis, etc.) for production-grade multi-replica deployments.
    """

    def __init__(self, app, calls_per_minute: int = 60):
        super().__init__(app)
        self.calls_per_minute = calls_per_minute
        self.tokens_per_sec = calls_per_minute / 60.0
        self.state: dict[str, dict] = {}
        self.lock = threading.Lock()

    def _allow_request(self, key: str) -> bool:
        now = time.time()
        with self.lock:
            rec = self.state.get(key)
            if rec is None:
                # initialize bucket
                self.state[key] = {"tokens": self.tokens_per_sec, "last": now}
                return True

            # refill
            delta = now - rec["last"]
            rec["tokens"] = min(
                rec["tokens"] + delta * self.tokens_per_sec, self.calls_per_minute
            )
            rec["last"] = now
            if rec["tokens"] >= 1.0:
                rec["tokens"] -= 1.0
                return True
            return False

    async def dispatch(self, request: Request, call_next) -> Response:
        logger = get_logger("robovision.ratelimit")
        client_host = request.client.host if request.client else "unknown"
        allowed = self._allow_request(client_host)
        if not allowed:
            logger.warning(
                "rate_limited", extra={"component": "ratelimit", "ip": client_host}
            )
            return Response(
                content="Too many requests", status_code=HTTP_429_TOO_MANY_REQUESTS
            )
        return await call_next(request)
