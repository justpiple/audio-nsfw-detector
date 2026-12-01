"""Liveness, readiness, and service status endpoints."""

from __future__ import annotations

import shutil

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.config import Settings
from app.fingerprint import FingerprintStore
from app.inference import AudioModerationPipeline
from app.responses import ok_response
from app.schemas import ApiResponse, HealthData, LivenessData, ReadinessData

router = APIRouter(tags=["Health"])


def _get_binaries_available(request: Request) -> dict[str, bool]:
    cached = getattr(request.app.state, "binaries_available", None)
    if isinstance(cached, dict):
        return cached
    return {
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "fpcalc": shutil.which("fpcalc") is not None,
    }


@router.get("/health/live", response_model=ApiResponse[LivenessData])
def health_live(request: Request) -> ApiResponse[LivenessData]:
    """Lightweight liveness probe confirming the ASGI process is responsive."""
    return ok_response(
        request,
        message="Service is alive",
        data=LivenessData(status="alive"),
    )


@router.get("/health/ready", response_model=ApiResponse[ReadinessData])
def health_ready(request: Request) -> ApiResponse[ReadinessData] | JSONResponse:
    """Readiness probe verifying ONNX sessions and ffmpeg are available."""
    pipeline: AudioModerationPipeline | None = getattr(request.app.state, "pipeline", None)
    models_loaded = (
        pipeline.models_loaded
        if pipeline is not None
        else {"ced_small": False, "clap_audio": False}
    )
    binaries_available = _get_binaries_available(request)
    is_ready = all(models_loaded.values()) and binaries_available.get("ffmpeg", False)

    payload = ok_response(
        request,
        message="Service is ready" if is_ready else "Service is not ready",
        data=ReadinessData(
            status="ready" if is_ready else "not_ready",
            models_loaded=models_loaded,
            binaries_available=binaries_available,
        ),
    )
    if not is_ready:
        return JSONResponse(status_code=503, content=payload.model_dump())
    return payload


@router.get("/health", response_model=ApiResponse[HealthData])
def health(request: Request) -> ApiResponse[HealthData]:
    """Return service status, ONNX/binary availability, fingerprint count, and cascade thresholds."""
    pipeline: AudioModerationPipeline = request.app.state.pipeline
    fp_store: FingerprintStore = request.app.state.fp_store
    active_cfg: Settings = request.app.state.settings
    binaries_available = _get_binaries_available(request)
    models_loaded = pipeline.models_loaded
    is_ok = all(models_loaded.values()) and binaries_available.get("ffmpeg", False)

    return ok_response(
        request,
        message="Service is healthy" if is_ok else "Service is degraded",
        data=HealthData(
            status="ok" if is_ok else "degraded",
            models_loaded=models_loaded,
            binaries_available=binaries_available,
            fingerprint_count=fp_store.count(),
            cascade_config=pipeline.cascade_config,
            max_upload_mb=active_cfg.max_upload_mb,
            classifier_version=pipeline.classifier_version,
            classifier_exported_at=pipeline.classifier_exported_at,
        ),
    )
