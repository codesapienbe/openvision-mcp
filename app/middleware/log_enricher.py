from __future__ import annotations

import logging
import contextvars
from uuid import uuid4
from typing import Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response


# Context variables to hold request-scoped identifiers for logging
_ctx_correlation_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "correlation_id", default=None
)
_ctx_request_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "request_id", default=None
)
_ctx_user_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "user_id", default=None
)
_ctx_method: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "method", default=None
)
_ctx_path: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "path", default=None
)


class RequestContextFilter(logging.Filter):
    """Logging filter that injects request-scoped context from contextvars
    into LogRecord attributes so formatters can emit them.
    """

    def filter(self, record: logging.LogRecord) -> bool:  # pragma: no cover - thin wrapper
        try:
            record.correlation_id = _ctx_correlation_id.get()
            record.request_id = _ctx_request_id.get()
            record.user_id = _ctx_user_id.get()
            record.method = _ctx_method.get()
            record.path = _ctx_path.get()
        except Exception:
            # ensure attributes exist even if contextvar access fails
            record.correlation_id = None
            record.request_id = None
            record.user_id = None
            record.method = None
            record.path = None
        return True


# Attach the filter to the root logger so all loggers inherit it
logging.getLogger().addFilter(RequestContextFilter())


class LoggingContextMiddleware(BaseHTTPMiddleware):
    """Middleware that establishes request-scoped identifiers and stores them
    in both `request.state` and contextvars so logging can be enriched.

    Behavior:
    - Uses `X-Request-ID` header if present or generates a UUIDv4 for `request_id`.
    - Uses `request.state.correlation_id` (set by the CorrelationIdMiddleware)
      when available, otherwise falls back to `X-Correlation-ID` header or a
      generated UUIDv4.
    - Optionally captures `user_id` if authentication middleware sets it on
      `request.state.user` or similar (left as None by default).
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        # prefer incoming request-id header else generate
        req_id_header = request.headers.get("X-Request-ID")
        request_id = req_id_header or str(uuid4())

        # correlation id may be set by CorrelationIdMiddleware earlier; fallback
        corr = getattr(request.state, "correlation_id", None) or request.headers.get(
            "X-Correlation-ID"
        ) or str(uuid4())

        # user id could be set by authentication middleware; capture if present
        user_id = getattr(request.state, "user_id", None) or getattr(request.state, "user", None)
        if isinstance(user_id, (str, int)):
            user_id_val = str(user_id)
        else:
            user_id_val = None

        # persist on request.state for other middlewares/handlers
        request.state.request_id = request_id
        request.state.request_method = request.method
        request.state.request_path = request.url.path

        # set contextvars for logging enrichment and keep tokens to reset later
        corr_token = _ctx_correlation_id.set(corr)
        req_token = _ctx_request_id.set(request_id)
        user_token = _ctx_user_id.set(user_id_val)
        method_token = _ctx_method.set(request.method)
        path_token = _ctx_path.set(request.url.path)

        try:
            response = await call_next(request)
            # expose ids on response headers for tracing
            try:
                if hasattr(response, "headers"):
                    response.headers["X-Correlation-ID"] = corr
                    response.headers["X-Request-ID"] = request_id
            except Exception:
                pass
            return response
        finally:
            # reset contextvars to previous values to avoid leaking into other
            # asynchronous tasks
            try:
                _ctx_correlation_id.reset(corr_token)
                _ctx_request_id.reset(req_token)
                _ctx_user_id.reset(user_token)
                _ctx_method.reset(method_token)
                _ctx_path.reset(path_token)
            except Exception:
                pass 