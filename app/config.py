"""Configuration settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


def _optional_float(env_name: str) -> Optional[float]:
    val = os.getenv(env_name)
    if val is None or val.strip() == "":
        return None
    return float(val)


def _csv_tuple(env_name: str) -> Tuple[str, ...]:
    val = os.getenv(env_name, "")
    return tuple(item.strip() for item in val.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the audio moderation service."""

    export_dir: Path
    ced_model_path: Path
    clap_model_path: Path
    classifier_path: Path
    fingerprints_path: Path
    fp_similarity_thresh: float
    max_upload_mb: float
    max_audio_seconds: int
    ort_threads: int
    log_level: str
    ced_allow_thresh_override: Optional[float] = None
    ced_block_thresh_override: Optional[float] = None
    ensemble_block_thresh_override: Optional[float] = None
    w_ced_override: Optional[float] = None
    w_clap_override: Optional[float] = None
    max_concurrent_jobs: int = 2
    cors_origins: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= self.fp_similarity_thresh <= 1.0:
            raise ValueError("fp_similarity_thresh must be within [0.0, 1.0]")
        if self.max_upload_mb <= 0.0:
            raise ValueError("max_upload_mb must be > 0")
        if self.max_audio_seconds <= 0:
            raise ValueError("max_audio_seconds must be > 0")
        if self.ort_threads < 1:
            raise ValueError("ort_threads must be >= 1")
        if self.max_concurrent_jobs < 1:
            raise ValueError("max_concurrent_jobs must be >= 1")

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @classmethod
    def from_env(cls) -> "Settings":
        export_dir = Path(os.getenv("EXPORT_DIR", "export"))
        return cls(
            export_dir=export_dir,
            ced_model_path=Path(os.getenv("CED_MODEL_PATH", str(export_dir / "ced_small.onnx"))),
            clap_model_path=Path(os.getenv("CLAP_MODEL_PATH", str(export_dir / "clap_audio.onnx"))),
            classifier_path=Path(os.getenv("CLASSIFIER_PATH", str(export_dir / "classifier.json"))),
            fingerprints_path=Path(os.getenv("FINGERPRINTS_PATH", str(export_dir / "fingerprints.json"))),
            fp_similarity_thresh=float(os.getenv("FP_SIMILARITY_THRESH", "0.85")),
            max_upload_mb=float(os.getenv("MAX_UPLOAD_MB", "5")),
            max_audio_seconds=int(os.getenv("MAX_AUDIO_SECONDS", "15")),
            ort_threads=int(os.getenv("OMP_NUM_THREADS", "2")),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            ced_allow_thresh_override=_optional_float("CED_ALLOW_THRESH"),
            ced_block_thresh_override=_optional_float("CED_BLOCK_THRESH"),
            ensemble_block_thresh_override=_optional_float("ENSEMBLE_BLOCK_THRESH"),
            w_ced_override=_optional_float("W_CED"),
            w_clap_override=_optional_float("W_CLAP"),
            max_concurrent_jobs=int(os.getenv("MAX_CONCURRENT_JOBS", "2")),
            cors_origins=_csv_tuple("CORS_ORIGINS"),
        )
