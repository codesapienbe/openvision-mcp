from uuid import uuid4

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

CORRELATION_HEADER = "X-Correlation-ID"


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        # prefer incoming header if provided, else generate
        corr_id = request.headers.get(CORRELATION_HEADER) or str(uuid4())
        request.state.correlation_id = corr_id
        response = await call_next(request)
        response.headers[CORRELATION_HEADER] = corr_id
        return response
