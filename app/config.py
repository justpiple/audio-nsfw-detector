"""Application configuration loaded via pydantic-settings (.env and environment)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_CED_MODEL_URL = (
    "https://github.com/justpiple/audio-nsfw-detector/releases/download/v1.0.0/ced_small.onnx"
)
DEFAULT_CLAP_MODEL_URL = (
    "https://github.com/justpiple/audio-nsfw-detector/releases/download/v1.0.0/clap_audio.onnx"
)
DEFAULT_CED_MODEL_SHA256 = "7ba1219ceea637cb2e75df805e4f9bc31147f950e5d3c49800a1f9d9cf65e134"
DEFAULT_CLAP_MODEL_SHA256 = "7cf110ba2e33b836160d3c487ca188a317f85de1577b8dc996ac1d72f05c95e4"

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """Runtime settings for the audio moderation service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    export_dir: Path = Field(default=Path("export"))
    defaults_dir: Path = Field(default=Path("/app/defaults"))
    ced_model_path: Path | None = Field(default=None)
    clap_model_path: Path | None = Field(default=None)
    classifier_path: Path | None = Field(default=None)
    fingerprints_path: Path | None = Field(default=None)

    fp_similarity_thresh: float = Field(default=0.85, ge=0.0, le=1.0)
    max_upload_mb: float = Field(default=5.0, gt=0.0)
    max_audio_seconds: int = Field(default=15, ge=1)
    ort_threads: int = Field(
        default=2,
        ge=1,
        validation_alias=AliasChoices("ORT_THREADS", "OMP_NUM_THREADS"),
    )
    log_level: LogLevel = Field(default="INFO")

    ced_allow_thresh_override: float | None = Field(
        default=None,
        validation_alias="CED_ALLOW_THRESH",
    )
    ced_block_thresh_override: float | None = Field(
        default=None,
        validation_alias="CED_BLOCK_THRESH",
    )
    ensemble_block_thresh_override: float | None = Field(
        default=None,
        validation_alias="ENSEMBLE_BLOCK_THRESH",
    )
    w_ced_override: float | None = Field(default=None, validation_alias="W_CED")
    w_clap_override: float | None = Field(default=None, validation_alias="W_CLAP")

    max_concurrent_jobs: int = Field(default=2, ge=1)
    job_queue_timeout_seconds: float = Field(default=15.0, gt=0.0)
    cors_origins: Annotated[tuple[str, ...], NoDecode] = Field(default=())

    auto_download_models: bool = Field(default=True)
    ced_model_url: str = Field(default=DEFAULT_CED_MODEL_URL)
    clap_model_url: str = Field(default=DEFAULT_CLAP_MODEL_URL)
    ced_model_sha256: str | None = Field(default=None)
    clap_model_sha256: str | None = Field(default=None)

    @field_validator(
        "ced_allow_thresh_override",
        "ced_block_thresh_override",
        "ensemble_block_thresh_override",
        "w_ced_override",
        "w_clap_override",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none_float(cls, value: Any) -> Any:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("ced_model_sha256", "clap_model_sha256", mode="before")
    @classmethod
    def _empty_str_to_none_str(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip().lower()
            return stripped if stripped else None
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            return tuple(item.strip() for item in value.split(",") if item.strip())
        return tuple(str(item).strip() for item in value if str(item).strip())

    @model_validator(mode="after")
    def _derive_paths_and_hashes(self) -> Settings:
        if self.ced_model_path is None:
            self.ced_model_path = self.export_dir / "ced_small.onnx"
        if self.clap_model_path is None:
            self.clap_model_path = self.export_dir / "clap_audio.onnx"
        if self.classifier_path is None:
            self.classifier_path = self.export_dir / "classifier.json"
        if self.fingerprints_path is None:
            self.fingerprints_path = self.export_dir / "fingerprints.json"

        if (
            self.ced_model_sha256 is None
            and "ced_model_sha256" not in self.model_fields_set
            and self.ced_model_url == DEFAULT_CED_MODEL_URL
        ):
            self.ced_model_sha256 = DEFAULT_CED_MODEL_SHA256

        if (
            self.clap_model_sha256 is None
            and "clap_model_sha256" not in self.model_fields_set
            and self.clap_model_url == DEFAULT_CLAP_MODEL_URL
        ):
            self.clap_model_sha256 = DEFAULT_CLAP_MODEL_SHA256

        return self

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def resolved_ced_model_path(self) -> Path:
        return self.ced_model_path or (self.export_dir / "ced_small.onnx")

    @property
    def resolved_clap_model_path(self) -> Path:
        return self.clap_model_path or (self.export_dir / "clap_audio.onnx")

    @property
    def resolved_classifier_path(self) -> Path:
        return self.classifier_path or (self.export_dir / "classifier.json")

    @property
    def resolved_fingerprints_path(self) -> Path:
        return self.fingerprints_path or (self.export_dir / "fingerprints.json")

    @classmethod
    def from_env(cls) -> Settings:
        """Load settings from environment variables and optional .env file."""
        return cls()
