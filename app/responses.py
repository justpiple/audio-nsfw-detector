"""Standardized API envelope builders and HTTP status-to-error-code mapping."""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from http import HTTPStatus
from typing import Any, TypeVar

from fastapi import Request
from fastapi.responses import JSONResponse

from app.schemas import ApiResponse, ErrorDetail, ResponseMeta

T = TypeVar("T")

_ERROR_CODE_MAP: dict[int, str] = {
    400: "BAD_REQUEST",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    413: "PAYLOAD_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
    422: "UNPROCESSABLE_ENTITY",
    500: "INTERNAL_SERVER_ERROR",
    503: "SERVICE_UNAVAILABLE",
}


def status_code_to_error_code(status_code: int) -> str:
    """Map an HTTP status code to a machine-readable error identifier."""
    if status_code in _ERROR_CODE_MAP:
        return _ERROR_CODE_MAP[status_code]
    try:
        return HTTPStatus(status_code).name
    except ValueError:
        return f"HTTP_{status_code}"


def build_meta(request: Request) -> ResponseMeta:
    """Construct response metadata from request-scoped state."""
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex[:12]
    start_time = getattr(request.state, "start_time", None)
    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2) if start_time else 0.0
    return ResponseMeta(
        timestamp=datetime.now(UTC).isoformat(),
        request_id=request_id,
        latency_ms=latency_ms,
    )


def ok_response(request: Request, message: str, data: T) -> ApiResponse[T]:
    """Wrap a successful payload in the standardized ApiResponse envelope."""
    return ApiResponse[T](
        success=True,
        message=message,
        data=data,
        error=None,
        meta=build_meta(request),
    )


def error_json(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    details: Any | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """Wrap an error payload in the standardized ApiResponse envelope."""
    body = ApiResponse[None](
        success=False,
        message=message,
        data=None,
        error=ErrorDetail(code=code, details=details),
        meta=build_meta(request),
    )
    return JSONResponse(status_code=status_code, content=body.model_dump(), headers=headers)
