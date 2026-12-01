"""Layer 1 Chromaprint blacklist management routes."""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app import fingerprint as fp_mod
from app.audio import extract_audio_48k
from app.config import Settings
from app.fingerprint import MIN_FP_OVERLAP, FingerprintStore, sanitize_entry_name
from app.responses import ok_response
from app.schemas import (
    ApiResponse,
    BlacklistData,
    BlacklistDeleteData,
    BlacklistEntry,
    BlacklistListData,
)
from app.upload import (
    acquire_job_slot,
    precheck_content_length,
    safe_suffix,
    save_upload_with_limit,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Blacklist"])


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

    duration, fp = fp_mod.extract_fpcalc(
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


@router.get("/blacklist", response_model=ApiResponse[BlacklistListData])
def list_blacklist(request: Request) -> ApiResponse[BlacklistListData]:
    """List metadata for all acoustic fingerprints stored in the Layer 1 blacklist."""
    fp_store: FingerprintStore = request.app.state.fp_store
    entries = fp_store.list_entries()
    return ok_response(
        request,
        message=f"Retrieved {len(entries)} blacklisted fingerprints",
        data=BlacklistListData(
            total_fingerprints=len(entries),
            items=[BlacklistEntry(**entry) for entry in entries],
        ),
    )


@router.post("/blacklist", response_model=ApiResponse[BlacklistData])
async def blacklist(
    request: Request,
    file: Annotated[UploadFile, File()],
    name: Annotated[str | None, Form()] = None,
) -> ApiResponse[BlacklistData]:
    """Extract a Chromaprint fingerprint from an upload and persist it to the blacklist."""
    t0 = time.perf_counter()
    active_cfg: Settings = request.app.state.settings
    fp_store: FingerprintStore = request.app.state.fp_store
    job_sem: asyncio.Semaphore = request.app.state.job_semaphore

    precheck_content_length(request, active_cfg.max_upload_bytes)
    entry_name = sanitize_entry_name(name or file.filename, fallback="unnamed")
    suffix = safe_suffix(file.filename)

    try:
        with tempfile.TemporaryDirectory(prefix="mod_blacklist_") as tmp:
            tmp_dir = Path(tmp)
            media_path = tmp_dir / f"input{suffix}"
            wav_path = tmp_dir / "audio_48k.wav"
            await save_upload_with_limit(file, media_path, active_cfg.max_upload_bytes)
            async with acquire_job_slot(job_sem, active_cfg.job_queue_timeout_seconds):
                duration, fp = await run_in_threadpool(
                    _extract_blacklist_fingerprint,
                    media_path,
                    wav_path,
                    active_cfg.max_audio_seconds,
                )
                total, added, stored_name = await run_in_threadpool(
                    fp_store.add_unique_and_persist,
                    entry_name,
                    duration,
                    fp,
                    True,
                )
    finally:
        await file.close()

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "blacklist_processed",
        extra={
            "endpoint": "/blacklist",
            "entry_name": stored_name,
            "requested_name": entry_name,
            "added": added,
            "duration": round(duration, 2),
            "fingerprint_length": len(fp),
            "total_fingerprints": total,
            "latency_ms": latency_ms,
        },
    )
    msg = (
        "Fingerprint added to blacklist"
        if added
        else f"Fingerprint already exists in blacklist as '{stored_name}'"
    )
    return ok_response(
        request,
        message=msg,
        data=BlacklistData(
            name=stored_name,
            duration=round(duration, 2),
            fingerprint_length=len(fp),
            total_fingerprints=total,
            added=added,
            existing_name=None if added else stored_name,
        ),
    )


@router.delete("/blacklist/{name:path}", response_model=ApiResponse[BlacklistDeleteData])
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
            "entry_name": name,
            "total_fingerprints": remaining,
        },
    )
    return ok_response(
        request,
        message=f"Removed '{name}' from blacklist",
        data=BlacklistDeleteData(
            name=name,
            removed=True,
            total_fingerprints=remaining,
        ),
    )
