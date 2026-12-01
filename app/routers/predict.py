"""Audio moderation inference route."""

from __future__ import annotations

import asyncio
import logging
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.config import Settings
from app.fingerprint import FingerprintStore, sanitize_entry_name
from app.inference import AudioModerationPipeline
from app.responses import ok_response
from app.schemas import ApiResponse, PredictData
from app.upload import (
    acquire_job_slot,
    precheck_content_length,
    safe_suffix,
    save_upload_with_limit,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Moderation"])


@router.post("/predict", response_model=ApiResponse[PredictData])
async def predict(
    request: Request,
    file: Annotated[UploadFile, File()],
    auto_blacklist: Annotated[bool, Form()] = False,
    name: Annotated[str | None, Form()] = None,
) -> ApiResponse[PredictData]:
    """Classify an uploaded audio/video clip through the 3-layer moderation cascade."""
    active_cfg: Settings = request.app.state.settings
    pipeline: AudioModerationPipeline = request.app.state.pipeline
    fp_store: FingerprintStore = request.app.state.fp_store
    job_sem: asyncio.Semaphore = request.app.state.job_semaphore

    precheck_content_length(request, active_cfg.max_upload_bytes)
    suffix = safe_suffix(file.filename)
    bl_label = sanitize_entry_name(name or file.filename, fallback="auto_blocked")

    try:
        with tempfile.TemporaryDirectory(prefix="mod_predict_") as tmp:
            tmp_dir = Path(tmp)
            media_path = tmp_dir / f"input{suffix}"
            await save_upload_with_limit(file, media_path, active_cfg.max_upload_bytes)
            async with acquire_job_slot(job_sem, active_cfg.job_queue_timeout_seconds):
                result = await run_in_threadpool(
                    pipeline.predict,
                    media_path,
                    tmp_dir,
                    fp_store,
                    auto_blacklist,
                    bl_label,
                )
    finally:
        await file.close()

    logger.info(
        "predict_completed",
        extra={
            "endpoint": "/predict",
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
    return ok_response(
        request,
        message=f"Audio classified as {result.decision} via {result.layer}",
        data=result,
    )
