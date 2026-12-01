"""Startup artifact seeding and atomic ONNX model download with SHA-256 verification."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from app.config import Settings
from app.logging_config import configure_logging

logger = logging.getLogger(__name__)

_DOWNLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB


def _seed_default_file(target_path: Path, default_path: Path) -> bool:
    """Copy a bundled default JSON file into target_path if target_path is missing."""
    if target_path.exists() and target_path.stat().st_size > 0:
        return False
    if not default_path.exists():
        return False
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        shutil.copyfile(default_path, tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    logger.info(
        "Seeded default artifact",
        extra={"source": str(default_path), "target": str(target_path)},
    )
    return True


def _validate_download_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Unsupported model download URL: {url!r}")


def download_file_atomic(
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    max_attempts: int = 3,
    timeout_seconds: float = 180.0,
) -> None:
    """Download `url` to `dest` atomically with retry and optional SHA-256 verification."""
    _validate_download_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{dest.name}.",
            suffix=".tmp",
            dir=str(dest.parent),
        )
        tmp_path = Path(tmp_name)
        hasher = hashlib.sha256()
        total_bytes = 0
        try:
            logger.info(
                "Downloading model artifact",
                extra={"url": url, "dest": str(dest), "attempt": attempt},
            )
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "audio-nsfw-detector-bootstrap/1.2"},
            )
            with (
                os.fdopen(fd, "wb") as out_fh,
                urllib.request.urlopen(req, timeout=timeout_seconds) as resp,
            ):
                while True:
                    chunk = resp.read(_DOWNLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    out_fh.write(chunk)
                    hasher.update(chunk)
                    total_bytes += len(chunk)
                out_fh.flush()
                os.fsync(out_fh.fileno())

            if total_bytes == 0:
                raise RuntimeError(f"Downloaded empty artifact from {url}")

            digest = hasher.hexdigest()
            if expected_sha256 and digest != expected_sha256.lower():
                raise ValueError(
                    f"SHA-256 mismatch for {dest.name}: expected {expected_sha256.lower()}, got {digest}"
                )

            os.replace(tmp_path, dest)
            logger.info(
                "Model artifact ready",
                extra={"dest": str(dest), "size_bytes": total_bytes, "sha256": digest},
            )
            return
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
            tmp_path.unlink(missing_ok=True)
            last_exc = exc
            logger.warning(
                "Model download attempt failed",
                extra={"dest": str(dest), "attempt": attempt, "error": str(exc)},
            )
            if attempt < max_attempts:
                time.sleep(min(2.0 * attempt, 5.0))

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Failed to download model artifact from {url}")


def ensure_artifacts(settings: Settings) -> None:
    """Ensure classifier.json, fingerprints.json, and ONNX encoders exist on disk."""
    defaults_dir = settings.defaults_dir
    _seed_default_file(
        settings.resolved_classifier_path,
        defaults_dir / "classifier.json",
    )
    _seed_default_file(
        settings.resolved_fingerprints_path,
        defaults_dir / "fingerprints.json",
    )

    model_specs = [
        (
            settings.resolved_ced_model_path,
            settings.ced_model_url,
            settings.ced_model_sha256,
        ),
        (
            settings.resolved_clap_model_path,
            settings.clap_model_url,
            settings.clap_model_sha256,
        ),
    ]
    for model_path, model_url, expected_sha256 in model_specs:
        if model_path.exists() and model_path.stat().st_size > 0:
            continue
        if not settings.auto_download_models:
            raise FileNotFoundError(
                f"Required model artifact missing and AUTO_DOWNLOAD_MODELS=false: {model_path}"
            )
        download_file_atomic(
            url=model_url,
            dest=model_path,
            expected_sha256=expected_sha256,
        )


def main() -> None:
    settings = Settings.from_env()
    configure_logging(settings.log_level)
    ensure_artifacts(settings)


if __name__ == "__main__":
    main()
