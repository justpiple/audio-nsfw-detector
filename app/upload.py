"""Upload streaming guardrails, filename sanitization, and bounded job concurrency."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import HTTPException, Request, UploadFile

_CHUNK_SIZE = 65536
_MULTIPART_OVERHEAD_BYTES = 65536


def safe_suffix(filename: str | None) -> str:
    """Extract a sanitized file extension for temporary upload paths."""
    raw = Path(filename or "upload.bin").suffix[:16]
    cleaned = "".join(ch for ch in raw if ch.isalnum() or ch == ".")
    if not cleaned.startswith(".") or len(cleaned) < 2 or cleaned.count(".") > 1:
        return ".bin"
    return cleaned


def check_oversized_content_length(request: Request, max_upload_bytes: int) -> str | None:
    """Return an error message when Content-Length clearly exceeds max_upload_bytes."""
    raw_len = request.headers.get("content-length")
    if not raw_len:
        return None
    try:
        content_length = int(raw_len)
    except ValueError:
        return None
    if content_length > max_upload_bytes + _MULTIPART_OVERHEAD_BYTES:
        return f"Upload exceeds maximum allowed size of {max_upload_bytes / (1024 * 1024):.2f} MB"
    return None


def precheck_content_length(request: Request, max_upload_bytes: int) -> None:
    """Fast-reject blatantly oversized requests before reading the multipart body."""
    err_msg = check_oversized_content_length(request, max_upload_bytes)
    if err_msg is not None:
        raise HTTPException(status_code=413, detail=err_msg)


async def save_upload_with_limit(upload: UploadFile, dest: Path, max_bytes: int) -> int:
    """Stream uploaded file to disk while strictly enforcing `max_bytes`."""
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


@asynccontextmanager
async def acquire_job_slot(
    semaphore: asyncio.Semaphore,
    timeout_seconds: float,
) -> AsyncIterator[None]:
    """Acquire a bounded inference slot or fail fast with 503 under burst load."""
    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=timeout_seconds)
    except TimeoutError as exc:
        raise HTTPException(
            status_code=503,
            detail="Moderation workers are busy; please retry shortly.",
            headers={"Retry-After": "2"},
        ) from exc
    try:
        yield
    finally:
        semaphore.release()
