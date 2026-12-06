"""HTTP request correlation, timing, and Prometheus metrics middleware."""
import logging
import time
import uuid
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.config import settings
from app.core.logging import org_id_ctx, request_id_ctx, user_id_ctx
from app.core.metrics import HTTP_REQUEST_DURATION_SECONDS, HTTP_REQUESTS_TOTAL

logger = logging.getLogger("intelligence_os.http")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attaches X-Request-ID, tracks latency, and records Prometheus HTTP metrics."""

    async def dispatch(self, request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token_req = request_id_ctx.set(req_id)
        token_org = org_id_ctx.set(None)
        token_usr = user_id_ctx.set(None)

        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            elapsed = time.perf_counter() - start
            route = request.scope.get("route")
            route_path = getattr(route, "path", request.url.path)

            if settings.METRICS_ENABLED:
                HTTP_REQUESTS_TOTAL.labels(
                    method=request.method,
                    path=route_path,
                    status_code=str(status_code),
                ).inc()
                HTTP_REQUEST_DURATION_SECONDS.labels(
                    method=request.method,
                    path=route_path,
                ).observe(elapsed)

            if route_path != "/metrics":
                logger.info(
                    f"{request.method} {request.url.path} -> {status_code} ({elapsed * 1000:.1f}ms)"
                )

            request_id_ctx.reset(token_req)
            org_id_ctx.reset(token_org)
            user_id_ctx.reset(token_usr)
