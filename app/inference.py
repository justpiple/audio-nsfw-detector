"""3-Layer Cascade inference engine (fpcalc -> CED-Small ONNX -> CLAP ONNX)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import struct
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort

from app.audio import (
    CLAP_MAX_SAMPLES,
    extract_audio_48k,
    extract_ced_features,
    extract_clap_features,
    resample_48k_to_16k,
    trim_and_clamp_48k,
)
from app.config import Settings
from app.fingerprint import MIN_FP_OVERLAP, FingerprintStore, extract_fpcalc, sanitize_entry_name
from app.schemas import CascadeConfig, PredictData
from app.windowing import compute_window_starts

logger = logging.getLogger(__name__)

# CED-Small ONNX time_pos_embed supports at most 1012 frames (~10.12s @ 16 kHz)
CED_MAX_FRAMES = 1000
CED_STRIDE_FRAMES = CED_MAX_FRAMES // 2
CED_MIN_TAIL_FRAMES = 16
CLAP_STRIDE_SAMPLES = CLAP_MAX_SAMPLES // 2
CLAP_MIN_TAIL_SAMPLES = 7680


def _effective_ort_threads(requested: int) -> int:
    """Cap intra-op threads to container CPU affinity quota when available."""
    try:
        affinity = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
        if affinity > 0:
            return max(1, min(requested, affinity))
    except (AttributeError, OSError):
        pass
    return max(1, requested)


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class LinearProbe:
    """StandardScaler + LogisticRegression binary classifier loaded from classifier.json."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.mean = np.asarray(params["mean"], dtype=np.float64)
        raw_scale = np.asarray(params["scale"], dtype=np.float64)
        self.scale = np.where(raw_scale == 0.0, 1.0, raw_scale)
        self.coef = np.asarray(params["coef"], dtype=np.float64)
        self.intercept = float(params["intercept"])

    def predict_proba(self, embedding: np.ndarray) -> float:
        emb = np.asarray(embedding, dtype=np.float64).reshape(-1)
        z = (emb - self.mean) / self.scale
        logit = float(np.dot(z, self.coef) + self.intercept)
        logit = float(np.clip(logit, -60.0, 60.0))
        return float(1.0 / (1.0 + np.exp(-logit)))


def _fingerprint_short_hash(fingerprint: Sequence[int]) -> str:
    """Return an 8-char SHA-256 prefix uniquely identifying a Chromaprint vector."""
    packed = struct.pack(f">{len(fingerprint)}I", *(int(x) & 0xFFFFFFFF for x in fingerprint))
    return hashlib.sha256(packed).hexdigest()[:8]


class AudioModerationPipeline:
    """Thread-safe 3-layer audio moderation cascade."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._ced_lock = threading.Lock()
        self._clap_lock = threading.Lock()

        classifier_path = settings.resolved_classifier_path
        ced_model_path = settings.resolved_ced_model_path
        clap_model_path = settings.resolved_clap_model_path

        with classifier_path.open("r", encoding="utf-8") as fh:
            clf_data = json.load(fh)

        self.classifier_version: int | None = (
            int(clf_data["version"]) if "version" in clf_data else None
        )
        self.classifier_exported_at: str | None = (
            str(clf_data["exported_at"]) if "exported_at" in clf_data else None
        )

        cascade_raw = clf_data["cascade"]
        self.cascade_config = CascadeConfig(
            ced_allow_thresh=(
                settings.ced_allow_thresh_override
                if settings.ced_allow_thresh_override is not None
                else float(cascade_raw["ced_allow_thresh"])
            ),
            ced_block_thresh=(
                settings.ced_block_thresh_override
                if settings.ced_block_thresh_override is not None
                else float(cascade_raw["ced_block_thresh"])
            ),
            w_clap=(
                settings.w_clap_override
                if settings.w_clap_override is not None
                else float(cascade_raw["w_clap"])
            ),
            w_ced=(
                settings.w_ced_override
                if settings.w_ced_override is not None
                else float(cascade_raw["w_ced"])
            ),
            ensemble_block_thresh=(
                settings.ensemble_block_thresh_override
                if settings.ensemble_block_thresh_override is not None
                else float(cascade_raw["ensemble_block_thresh"])
            ),
            fp_similarity_thresh=settings.fp_similarity_thresh,
        )
        self._validate_cascade_config(self.cascade_config)

        models_data = clf_data["models"]
        self.ced_probe = LinearProbe(models_data["ced_small"])
        self.clap_probe = LinearProbe(models_data["clap_audio"])

        expected_hashes = clf_data.get("onnx_sha256")
        if isinstance(expected_hashes, dict):
            self._check_model_hash("ced_small", ced_model_path, expected_hashes.get("ced_small"))
            self._check_model_hash("clap_audio", clap_model_path, expected_hashes.get("clap_audio"))

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = _effective_ort_threads(settings.ort_threads)
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._ced_sess = ort.InferenceSession(
            str(ced_model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._ced_input_name = self._ced_sess.get_inputs()[0].name
        self._ced_output_name = self._ced_sess.get_outputs()[0].name

        self._clap_sess = ort.InferenceSession(
            str(clap_model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._clap_input_name = self._clap_sess.get_inputs()[0].name
        self._clap_output_name = self._clap_sess.get_outputs()[0].name

    @staticmethod
    def _check_model_hash(name: str, model_path: Path, expected: str | None) -> None:
        if not expected or not model_path.exists():
            return
        actual = _file_sha256(model_path)
        if actual != expected:
            logger.warning(
                "ONNX model SHA-256 differs from classifier.json metadata",
                extra={"model": name, "expected": expected, "actual": actual},
            )

    @staticmethod
    def _validate_cascade_config(cfg: CascadeConfig) -> None:
        if not 0.0 <= cfg.ced_allow_thresh <= cfg.ced_block_thresh <= 1.0:
            raise ValueError(
                "Invalid CED thresholds: require 0 <= ced_allow_thresh <= ced_block_thresh <= 1"
            )
        if not 0.0 <= cfg.ensemble_block_thresh <= 1.0:
            raise ValueError("ensemble_block_thresh must be within [0.0, 1.0]")
        if cfg.w_ced < 0.0 or cfg.w_clap < 0.0 or (cfg.w_ced + cfg.w_clap) <= 0.0:
            raise ValueError(
                "Ensemble weights w_ced and w_clap must be non-negative with positive sum"
            )

    @property
    def models_loaded(self) -> dict[str, bool]:
        return {
            "ced_small": self._ced_sess is not None,
            "clap_audio": self._clap_sess is not None,
        }

    def warmup(self) -> None:
        """Run a lightweight dummy pass through both ONNX sessions to warm memory arenas."""
        ced_dummy = np.zeros((1, 64, 101), dtype=np.float32)
        clap_dummy = np.zeros((1, 1, 1001, 64), dtype=np.float32)
        with self._ced_lock:
            self._ced_sess.run([self._ced_output_name], {self._ced_input_name: ced_dummy})
        with self._clap_lock:
            self._clap_sess.run([self._clap_output_name], {self._clap_input_name: clap_dummy})
        logger.info("ONNX Runtime warmup completed")

    def score_ced(self, wav_16k: np.ndarray) -> float:
        """Run CED-Small ONNX over 10s sliding windows (50% overlap) and return max probability."""
        features = extract_ced_features(wav_16k)
        total_frames = features.shape[-1]
        if total_frames <= CED_MAX_FRAMES:
            windows = [features]
        else:
            starts = compute_window_starts(
                total_len=total_frames,
                window_len=CED_MAX_FRAMES,
                stride=CED_STRIDE_FRAMES,
                min_tail_delta=CED_MIN_TAIL_FRAMES,
            )
            windows = [np.ascontiguousarray(features[:, :, s : s + CED_MAX_FRAMES]) for s in starts]

        best_prob = 0.0
        with self._ced_lock:
            for win in windows:
                emb = self._ced_sess.run(
                    [self._ced_output_name],
                    {self._ced_input_name: win},
                )[0][0]
                prob = self.ced_probe.predict_proba(emb)
                if prob > best_prob:
                    best_prob = prob
        return best_prob

    def score_clap(self, wav_48k: np.ndarray) -> float:
        """Run CLAP Audio ONNX over 10s sliding windows (50% overlap) and return max probability."""
        wav = np.asarray(wav_48k, dtype=np.float32).reshape(-1)
        if wav.size <= CLAP_MAX_SAMPLES:
            chunks = [wav]
        else:
            starts = compute_window_starts(
                total_len=wav.size,
                window_len=CLAP_MAX_SAMPLES,
                stride=CLAP_STRIDE_SAMPLES,
                min_tail_delta=CLAP_MIN_TAIL_SAMPLES,
            )
            chunks = [wav[s : s + CLAP_MAX_SAMPLES] for s in starts]

        best_prob = 0.0
        with self._clap_lock:
            for chunk in chunks:
                features = extract_clap_features(chunk)
                emb = self._clap_sess.run(
                    [self._clap_output_name],
                    {self._clap_input_name: features},
                )[0][0]
                prob = self.clap_probe.predict_proba(emb)
                if prob > best_prob:
                    best_prob = prob
        return best_prob

    @staticmethod
    def _maybe_auto_blacklist(
        fp_store: FingerprintStore,
        auto_blacklist: bool,
        blacklist_name: str | None,
        fp_duration: float,
        query_fp: Sequence[int],
    ) -> tuple[bool, str | None]:
        logger.debug(
            "Evaluating auto-blacklist: enabled=%s fp_len=%d min_overlap=%d",
            auto_blacklist,
            len(query_fp),
            MIN_FP_OVERLAP,
        )
        if not auto_blacklist or len(query_fp) < MIN_FP_OVERLAP:
            return False, None
        base_name = sanitize_entry_name(blacklist_name, fallback="auto_blocked")
        entry_name = f"{base_name}_{_fingerprint_short_hash(query_fp)}"
        _, added, stored_name = fp_store.add_unique_and_persist(
            name=entry_name,
            duration=fp_duration,
            fingerprint=query_fp,
            upsert_by_name=False,
        )
        return added, (stored_name if added else None)

    def predict(
        self,
        media_path: Path,
        work_dir: Path,
        fp_store: FingerprintStore,
        auto_blacklist: bool = False,
        blacklist_name: str | None = None,
    ) -> PredictData:
        """Run the full 3-layer moderation cascade on an uploaded media file."""
        t0 = time.perf_counter()
        wav_48k_path = work_dir / "audio_48k.wav"

        # 0. Audio Extraction
        wav_48k = extract_audio_48k(
            media_path,
            wav_48k_path,
            max_seconds=self.settings.max_audio_seconds,
        )
        if wav_48k is None:
            return PredictData(
                decision="allow",
                score=0.0,
                layer="no_audio",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 1. Layer 1: Chromaprint Acoustic Fingerprinting
        fp_duration, query_fp = extract_fpcalc(
            wav_48k_path,
            length_seconds=self.settings.max_audio_seconds,
        )
        matched_name, fp_sim = fp_store.match(
            query_fp,
            threshold=self.cascade_config.fp_similarity_thresh,
        )
        if matched_name is not None:
            return PredictData(
                decision="block",
                score=round(fp_sim, 6),
                layer="fpcalc",
                matched=matched_name,
                fp_similarity=round(fp_sim, 6),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 2. Layer 2: Fast Classifier (CED-Small @ 16 kHz)
        trimmed_48k = trim_and_clamp_48k(
            wav_48k,
            max_duration_s=self.settings.max_audio_seconds,
        )
        wav_16k = resample_48k_to_16k(trimmed_48k)
        p_ced = self.score_ced(wav_16k)

        if p_ced < self.cascade_config.ced_allow_thresh:
            return PredictData(
                decision="allow",
                score=round(p_ced, 6),
                layer="ced_fast",
                ced_score=round(p_ced, 6),
                fp_similarity=round(fp_sim, 6),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if p_ced >= self.cascade_config.ced_block_thresh:
            bl_ok, bl_name = self._maybe_auto_blacklist(
                fp_store, auto_blacklist, blacklist_name, fp_duration, query_fp
            )
            return PredictData(
                decision="block",
                score=round(p_ced, 6),
                layer="ced_fast",
                ced_score=round(p_ced, 6),
                fp_similarity=round(fp_sim, 6),
                auto_blacklisted=bl_ok,
                auto_blacklist_name=bl_name,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 3. Layer 3: Gray-zone Escalation (CLAP @ 48 kHz + weighted ensemble)
        p_clap = self.score_clap(trimmed_48k)
        p_ensemble = self.cascade_config.w_clap * p_clap + self.cascade_config.w_ced * p_ced
        decision: Literal["allow", "block"] = (
            "block" if p_ensemble >= self.cascade_config.ensemble_block_thresh else "allow"
        )
        bl_ok, bl_name = (
            self._maybe_auto_blacklist(
                fp_store, auto_blacklist, blacklist_name, fp_duration, query_fp
            )
            if decision == "block"
            else (False, None)
        )
        return PredictData(
            decision=decision,
            score=round(p_ensemble, 6),
            layer="cascade",
            ced_score=round(p_ced, 6),
            clap_score=round(p_clap, 6),
            fp_similarity=round(fp_sim, 6),
            auto_blacklisted=bl_ok,
            auto_blacklist_name=bl_name,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
