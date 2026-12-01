"""Pydantic response and configuration schemas with a standardized API envelope."""

from __future__ import annotations

from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ErrorDetail(BaseModel):
    """Structured error payload for failed API requests."""

    code: str
    details: Any | None = None


class ResponseMeta(BaseModel):
    """Request-level metadata attached to every API response."""

    timestamp: str
    request_id: str
    latency_ms: float


class ApiResponse(BaseModel, Generic[T]):
    """Standardized response envelope across all endpoints and error handlers."""

    success: bool
    message: str
    data: T | None = None
    error: ErrorDetail | None = None
    meta: ResponseMeta


class CascadeConfig(BaseModel):
    """Active threshold and weighting configuration for the 3-layer cascade."""

    ced_allow_thresh: float
    ced_block_thresh: float
    w_clap: float
    w_ced: float
    ensemble_block_thresh: float
    fp_similarity_thresh: float


class LivenessData(BaseModel):
    """Liveness probe response."""

    status: Literal["alive"]


class ReadinessData(BaseModel):
    """Readiness probe response."""

    status: Literal["ready", "not_ready"]
    models_loaded: dict[str, bool]
    binaries_available: dict[str, bool] = Field(default_factory=dict)


class HealthData(BaseModel):
    """Service readiness, model status, fingerprint count, and cascade config."""

    status: Literal["ok", "degraded"]
    models_loaded: dict[str, bool]
    binaries_available: dict[str, bool] = Field(default_factory=dict)
    fingerprint_count: int
    cascade_config: CascadeConfig
    max_upload_mb: float
    classifier_version: int | None = None
    classifier_exported_at: str | None = None


class PredictData(BaseModel):
    """Moderation verdict and per-layer telemetry for a single media upload."""

    decision: Literal["allow", "block"]
    score: float
    layer: Literal["no_audio", "fpcalc", "ced_fast", "cascade"]
    ced_score: float | None = None
    clap_score: float | None = None
    matched: str | None = None
    fp_similarity: float | None = None
    auto_blacklisted: bool = False
    auto_blacklist_name: str | None = None
    latency_ms: float


class BlacklistData(BaseModel):
    """Confirmation payload after adding an acoustic fingerprint to the blacklist."""

    name: str
    duration: float
    fingerprint_length: int
    total_fingerprints: int
    added: bool = True
    existing_name: str | None = None


class BlacklistEntry(BaseModel):
    """Metadata summary for a single blacklisted fingerprint."""

    name: str
    duration: float
    fingerprint_length: int


class BlacklistListData(BaseModel):
    """List of all blacklisted fingerprint summaries."""

    total_fingerprints: int
    items: list[BlacklistEntry]


class BlacklistDeleteData(BaseModel):
    """Confirmation payload after removing an acoustic fingerprint from the blacklist."""

    name: str
    removed: bool
    total_fingerprints: int
