"""FastAPI entrypoint for the real-time 3-layer audio moderation microservice."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import sys
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from http import HTTPStatus
from pathlib import Path
from typing import Annotated, Any, Dict, Optional, TypeVar

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.audio import extract_audio_48k
from app.config import Settings
from app.fingerprint import MIN_FP_OVERLAP, FingerprintStore, extract_fpcalc
from app.inference import AudioModerationPipeline
from app.schemas import (
    ApiResponse,
    BlacklistData,
    BlacklistDeleteData,
    BlacklistEntry,
    BlacklistListData,
    ErrorDetail,
    HealthData,
    PredictData,
    ResponseMeta,
)

T = TypeVar("T")

_STANDARD_LOG_ATTRS = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys())


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line structured JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, val in record.__dict__.items():
            if key not in _STANDARD_LOG_ATTRS and not key.startswith("_"):
                payload[key] = val
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level, logging.INFO))
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.handlers = [handler]


logger = logging.getLogger("audio_moderator.api")

_CHUNK_SIZE = 65536


_ERROR_CODE_MAP: Dict[int, str] = {
    400: "BAD_REQUEST",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    413: "PAYLOAD_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
    422: "UNPROCESSABLE_ENTITY",
    500: "INTERNAL_SERVER_ERROR",
}


def _status_code_to_error_code(status_code: int) -> str:
    if status_code in _ERROR_CODE_MAP:
        return _ERROR_CODE_MAP[status_code]
    try:
        return HTTPStatus(status_code).name
    except ValueError:
        return f"HTTP_{status_code}"


def _build_meta(request: Request) -> ResponseMeta:
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex[:12]
    start_time = getattr(request.state, "start_time", None)
    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2) if start_time else 0.0
    return ResponseMeta(
        timestamp=datetime.now(timezone.utc).isoformat(),
        request_id=request_id,
        latency_ms=latency_ms,
    )


def _ok(request: Request, message: str, data: T) -> ApiResponse[T]:
    return ApiResponse[T](
        success=True,
        message=message,
        data=data,
        error=None,
        meta=_build_meta(request),
    )


def _error_json(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    details: Optional[Any] = None,
) -> JSONResponse:
    body = ApiResponse[None](
        success=False,
        message=message,
        data=None,
        error=ErrorDetail(code=code, details=details),
        meta=_build_meta(request),
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


async def _save_upload_with_limit(upload: UploadFile, dest: Path, max_bytes: int) -> int:
    """Stream uploaded file to disk while enforcing MAX_UPLOAD_MB."""
    total = 0
    with dest.open("wb") as fh:
        while True:
            chunk = await upload.read(_CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload exceeds maximum allowed size of {max_bytes / (1024 * 1024):.2f} MB",
                )
            fh.write(chunk)
    return total


def _safe_suffix(filename: Optional[str]) -> str:
    raw = Path(filename or "upload.bin").suffix[:16]
    cleaned = "".join(ch for ch in raw if ch.isalnum() or ch == ".")
    return cleaned if cleaned.startswith(".") else ".bin"


def _extract_blacklist_fingerprint(
    media_path: Path,
    wav_path: Path,
    max_audio_seconds: int,
) -> tuple[float, list[int]]:
    wav_48k = extract_audio_48k(
        media_path,
        wav_path,
        max_seconds=max_audio_seconds,
    )
    if wav_48k is None:
        raise HTTPException(
            status_code=422,
            detail="Uploaded file does not contain a valid audio stream.",
        )

    duration, fp = extract_fpcalc(
        wav_path,
        length_seconds=max_audio_seconds,
    )
    if len(fp) < MIN_FP_OVERLAP:
        raise HTTPException(
            status_code=422,
            detail=(
                "Failed to extract usable Chromaprint fingerprint "
                f"(need >= {MIN_FP_OVERLAP} subfingerprints; audio may be too short or silent)."
            ),
        )
    return duration, fp


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Construct the FastAPI application with lifespan-managed ONNX & fingerprint state."""
    cfg = settings or Settings.from_env()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        logger.info(
            "Loading moderation models and fingerprint store",
            extra={"export_dir": str(cfg.export_dir)},
        )
        application.state.settings = cfg
        application.state.fp_store = FingerprintStore(cfg.fingerprints_path)
        application.state.pipeline = AudioModerationPipeline(cfg)
        application.state.job_semaphore = asyncio.Semaphore(cfg.max_concurrent_jobs)
        application.state.binaries_available = {
            "ffmpeg": shutil.which("ffmpeg") is not None,
            "fpcalc": shutil.which("fpcalc") is not None,
        }
        logger.info(
            "Service ready",
            extra={
                "fingerprint_count": application.state.fp_store.count(),
                "models_loaded": application.state.pipeline.models_loaded,
                "binaries_available": application.state.binaries_available,
            },
        )
        yield

    application = FastAPI(
        title="Real-Time Audio Moderation Microservice",
        version="1.1.0",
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
    async def attach_request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        request.state.start_time = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error_json(
            request=request,
            status_code=exc.status_code,
            code=_status_code_to_error_code(exc.status_code),
            message=str(exc.detail),
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _error_json(
            request=request,
            status_code=422,
            code="VALIDATION_ERROR",
            message="Request validation failed",
            details=exc.errors(),
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "unhandled_exception",
            extra={"request_id": getattr(request.state, "request_id", None)},
        )
        return _error_json(
            request=request,
            status_code=500,
            code="INTERNAL_SERVER_ERROR",
            message="Internal server error",
        )

    @application.get("/health", response_model=ApiResponse[HealthData])
    def health(request: Request) -> ApiResponse[HealthData]:
        """Return service readiness, ONNX/binary availability, and active cascade thresholds."""
        pipeline: AudioModerationPipeline = request.app.state.pipeline
        fp_store: FingerprintStore = request.app.state.fp_store
        active_cfg: Settings = request.app.state.settings
        binaries_available: Dict[str, bool] = getattr(
            request.app.state,
            "binaries_available",
            {
                "ffmpeg": shutil.which("ffmpeg") is not None,
                "fpcalc": shutil.which("fpcalc") is not None,
            },
        )
        return _ok(
            request,
            message="Service is healthy",
            data=HealthData(
                status="ok",
                models_loaded=pipeline.models_loaded,
                binaries_available=binaries_available,
                fingerprint_count=fp_store.count(),
                cascade_config=pipeline.cascade_config,
                max_upload_mb=active_cfg.max_upload_mb,
                classifier_version=pipeline.classifier_version,
                classifier_exported_at=pipeline.classifier_exported_at,
            ),
        )

    @application.post("/predict", response_model=ApiResponse[PredictData])
    async def predict(
        request: Request,
        file: Annotated[UploadFile, File()],
        auto_blacklist: Annotated[bool, Form()] = False,
        name: Annotated[Optional[str], Form()] = None,
    ) -> ApiResponse[PredictData]:
        """Classify an uploaded audio/video clip through the 3-layer moderation cascade."""
        active_cfg: Settings = request.app.state.settings
        pipeline: AudioModerationPipeline = request.app.state.pipeline
        fp_store: FingerprintStore = request.app.state.fp_store
        job_sem: asyncio.Semaphore = request.app.state.job_semaphore

        suffix = _safe_suffix(file.filename)
        bl_label = (name or file.filename or "auto_blocked").strip() or "auto_blocked"

        with tempfile.TemporaryDirectory(prefix="mod_predict_") as tmp:
            tmp_dir = Path(tmp)
            media_path = tmp_dir / f"input{suffix}"
            await _save_upload_with_limit(file, media_path, active_cfg.max_upload_bytes)
            async with job_sem:
                result = await run_in_threadpool(
                    pipeline.predict,
                    media_path,
                    tmp_dir,
                    fp_store,
                    auto_blacklist,
                    bl_label,
                )

        logger.info(
            "predict_completed",
            extra={
                "endpoint": "/predict",
                "request_id": request.state.request_id,
                "upload_filename": file.filename,
                "decision": result.decision,
                "layer": result.layer,
                "score": result.score,
                "ced_score": result.ced_score,
                "clap_score": result.clap_score,
                "matched": result.matched,
                "fp_similarity": result.fp_similarity,
                "auto_blacklist": auto_blacklist,
                "auto_blacklisted": result.auto_blacklisted,
                "auto_blacklist_name": result.auto_blacklist_name,
                "latency_ms": result.latency_ms,
            },
        )
        return _ok(
            request,
            message=f"Audio classified as {result.decision} via {result.layer}",
            data=result,
        )

    @application.get("/blacklist", response_model=ApiResponse[BlacklistListData])
    def list_blacklist(request: Request) -> ApiResponse[BlacklistListData]:
        """List metadata for all acoustic fingerprints stored in the Layer 1 blacklist."""
        fp_store: FingerprintStore = request.app.state.fp_store
        entries = fp_store.list_entries()
        return _ok(
            request,
            message=f"Retrieved {len(entries)} blacklisted fingerprints",
            data=BlacklistListData(
                total_fingerprints=len(entries),
                items=[BlacklistEntry(**entry) for entry in entries],
            ),
        )

    @application.post("/blacklist", response_model=ApiResponse[BlacklistData])
    async def blacklist(
        request: Request,
        file: Annotated[UploadFile, File()],
        name: Annotated[Optional[str], Form()] = None,
    ) -> ApiResponse[BlacklistData]:
        """Extract a Chromaprint fingerprint from an upload and persist it to the blacklist."""
        t0 = time.perf_counter()
        active_cfg: Settings = request.app.state.settings
        fp_store: FingerprintStore = request.app.state.fp_store
        job_sem: asyncio.Semaphore = request.app.state.job_semaphore

        entry_name = (name or file.filename or "unnamed").strip() or "unnamed"
        suffix = _safe_suffix(file.filename)

        with tempfile.TemporaryDirectory(prefix="mod_blacklist_") as tmp:
            tmp_dir = Path(tmp)
            media_path = tmp_dir / f"input{suffix}"
            wav_path = tmp_dir / "audio_48k.wav"
            await _save_upload_with_limit(file, media_path, active_cfg.max_upload_bytes)
            async with job_sem:
                duration, fp = await run_in_threadpool(
                    _extract_blacklist_fingerprint,
                    media_path,
                    wav_path,
                    active_cfg.max_audio_seconds,
                )
                total = await run_in_threadpool(
                    fp_store.add_and_persist,
                    entry_name,
                    duration,
                    fp,
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.info(
            "blacklist_added",
            extra={
                "endpoint": "/blacklist",
                "request_id": request.state.request_id,
                "entry_name": entry_name,
                "duration": round(duration, 2),
                "fingerprint_length": len(fp),
                "total_fingerprints": total,
                "latency_ms": latency_ms,
            },
        )
        return _ok(
            request,
            message="Fingerprint added to blacklist",
            data=BlacklistData(
                name=entry_name,
                duration=round(duration, 2),
                fingerprint_length=len(fp),
                total_fingerprints=total,
            ),
        )

    @application.delete("/blacklist/{name:path}", response_model=ApiResponse[BlacklistDeleteData])
    async def delete_blacklist(request: Request, name: str) -> ApiResponse[BlacklistDeleteData]:
        """Remove a blacklisted fingerprint entry by name and persist the updated store."""
        fp_store: FingerprintStore = request.app.state.fp_store
        removed, remaining = await run_in_threadpool(fp_store.remove_and_persist, name)
        if not removed:
            raise HTTPException(
                status_code=404,
                detail=f"Blacklist entry '{name}' not found.",
            )
        logger.info(
            "blacklist_removed",
            extra={
                "endpoint": "/blacklist",
                "request_id": request.state.request_id,
                "entry_name": name,
                "total_fingerprints": remaining,
            },
        )
        return _ok(
            request,
            message=f"Removed '{name}' from blacklist",
            data=BlacklistDeleteData(
                name=name,
                removed=True,
                total_fingerprints=remaining,
            ),
        )

    return application


app = create_app()
