from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        # Common security headers
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy", "geolocation=(), microphone=()"
        )
        response.headers.setdefault("X-XSS-Protection", "1; mode=block")
        # HSTS only if secure; leave commented for dev
        # response.headers.setdefault(
        #     "Strict-Transport-Security",
        #     "max-age=63072000; includeSubDomains; preload",
        # )

        # Sanitize potentially sensitive response headers that could leak
        # credentials or server fingerprinting information.
        sensitive = {
            "authorization",
            "www-authenticate",
            "proxy-authorization",
            "x-api-key",
            "x-auth-token",
            "server",
        }
        # Collect header names to remove in a case-insensitive manner
        to_remove = [h for h in response.headers.keys() if h.lower() in sensitive]
        for h in to_remove:
            try:
                del response.headers[h]
            except Exception:
                # non-fatal if header cannot be removed
                pass
        return response
