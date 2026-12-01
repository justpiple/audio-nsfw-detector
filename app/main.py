"""FastAPI application factory for the real-time 3-layer audio moderation microservice."""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.audio import AudioDecoderUnavailableError
from app.bootstrap import ensure_artifacts
from app.config import Settings
from app.fingerprint import FingerprintStore
from app.inference import AudioModerationPipeline
from app.logging_config import configure_logging, request_id_var
from app.responses import error_json, status_code_to_error_code
from app.routers import blacklist, health, predict
from app.upload import check_oversized_content_length

logger = logging.getLogger("audio_moderator.api")

_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _resolve_request_id(header_value: str | None) -> str:
    if header_value and _VALID_REQUEST_ID.fullmatch(header_value.strip()):
        return header_value.strip()
    return uuid.uuid4().hex[:12]


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct the FastAPI application with lifespan-managed ONNX & fingerprint state."""
    cfg = settings or Settings.from_env()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Bootstrapping moderation artifacts and fingerprint store",
            extra={"export_dir": str(cfg.export_dir)},
        )
        await run_in_threadpool(ensure_artifacts, cfg)
        application.state.settings = cfg
        application.state.fp_store = FingerprintStore(cfg.resolved_fingerprints_path)
        pipeline = AudioModerationPipeline(cfg)
        await run_in_threadpool(pipeline.warmup)
        application.state.pipeline = pipeline
        application.state.job_semaphore = asyncio.Semaphore(cfg.max_concurrent_jobs)
        application.state.binaries_available = {
            "ffmpeg": shutil.which("ffmpeg") is not None,
            "fpcalc": shutil.which("fpcalc") is not None,
        }
        logger.info(
            "Service ready",
            extra={
                "fingerprint_count": application.state.fp_store.count(),
                "models_loaded": pipeline.models_loaded,
                "binaries_available": application.state.binaries_available,
            },
        )
        yield

    application = FastAPI(
        title="Real-Time Audio Moderation Microservice",
        version="1.2.0",
        description="3-layer cascade audio moderation (Chromaprint -> CED-Small -> CLAP)",
        lifespan=lifespan,
    )

    if cfg.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(cfg.cors_origins),
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["*"],
        )

    @application.middleware("http")
    async def attach_request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = _resolve_request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = request_id
        request.state.start_time = time.perf_counter()
        token = request_id_var.set(request_id)
        try:
            oversized_msg = (
                check_oversized_content_length(request, cfg.max_upload_bytes)
                if request.method == "POST" and request.url.path in {"/predict", "/blacklist"}
                else None
            )
            if oversized_msg is not None:
                response = error_json(
                    request=request,
                    status_code=413,
                    code="PAYLOAD_TOO_LARGE",
                    message=oversized_msg,
                )
            else:
                response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = request_id
        return response

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return error_json(
            request=request,
            status_code=exc.status_code,
            code=status_code_to_error_code(exc.status_code),
            message=str(exc.detail),
            headers=exc.headers,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return error_json(
            request=request,
            status_code=422,
            code="VALIDATION_ERROR",
            message="Request validation failed",
            details=exc.errors(),
        )

    @application.exception_handler(AudioDecoderUnavailableError)
    async def decoder_unavailable_handler(
        request: Request, exc: AudioDecoderUnavailableError
    ) -> JSONResponse:
        return error_json(
            request=request,
            status_code=503,
            code="SERVICE_UNAVAILABLE",
            message=str(exc),
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_exception")
        return error_json(
            request=request,
            status_code=500,
            code="INTERNAL_SERVER_ERROR",
            message="Internal server error",
        )

    application.include_router(health.router)
    application.include_router(predict.router)
    application.include_router(blacklist.router)

    return application


app = create_app()
