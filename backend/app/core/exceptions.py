"""Centralized domain exceptions and FastAPI exception handlers."""
import logging
from typing import Any, Dict, Optional
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from app.core.logging import request_id_ctx
from app.core.redaction import redact_credentials

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base application exception carrying HTTP status and structured error code."""

    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        error_code: str = "APP_ERROR",
        details: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details or {}
        self.headers = headers


class NotFoundError(AppError):
    def __init__(self, message: str = "Resource not found", error_code: str = "NOT_FOUND"):
        super().__init__(message=message, status_code=status.HTTP_404_NOT_FOUND, error_code=error_code)


class ForbiddenError(AppError):
    def __init__(self, message: str = "Forbidden", error_code: str = "FORBIDDEN"):
        super().__init__(message=message, status_code=status.HTTP_403_FORBIDDEN, error_code=error_code)


class UnauthorizedError(AppError):
    def __init__(
        self,
        message: str = "Could not validate authentication credentials",
        error_code: str = "UNAUTHORIZED",
    ):
        super().__init__(
            message=message,
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code=error_code,
            headers={"WWW-Authenticate": "Bearer"},
        )


class ConflictError(AppError):
    def __init__(self, message: str = "Resource conflict", error_code: str = "CONFLICT"):
        super().__init__(message=message, status_code=status.HTTP_409_CONFLICT, error_code=error_code)


class ValidationError(AppError):
    def __init__(self, message: str = "Invalid request", error_code: str = "VALIDATION_ERROR"):
        super().__init__(message=message, status_code=status.HTTP_400_BAD_REQUEST, error_code=error_code)


class PayloadTooLargeError(AppError):
    def __init__(self, message: str = "Payload too large", error_code: str = "PAYLOAD_TOO_LARGE"):
        super().__init__(
            message=message,
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            error_code=error_code,
        )


class ExternalServiceError(AppError):
    def __init__(
        self,
        message: str = "Upstream AI or infrastructure service unavailable",
        error_code: str = "EXTERNAL_SERVICE_ERROR",
        status_code: int = status.HTTP_503_SERVICE_UNAVAILABLE,
    ):
        super().__init__(message=message, status_code=status_code, error_code=error_code)


def register_exception_handlers(app: FastAPI) -> None:
    """Registers consistent JSON error handlers preserving 'detail' compatibility."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        payload: Dict[str, Any] = {
            "detail": redact_credentials(exc.message),
            "error_code": exc.error_code,
            "request_id": request_id_ctx.get(),
        }
        if exc.details:
            payload["details"] = exc.details
        return JSONResponse(
            status_code=exc.status_code,
            content=payload,
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def handle_unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        if isinstance(exc, HTTPException):
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail, "request_id": request_id_ctx.get()},
                headers=exc.headers,
            )
        logger.error(f"Unhandled exception on {request.method} {request.url.path}: {exc}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "An internal server error occurred.",
                "error_code": "INTERNAL_SERVER_ERROR",
                "request_id": request_id_ctx.get(),
            },
        )
