"""Shared training, windowing, grouping, and calibration helpers for ML probe scripts."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

from app.audio import (
    CLAP_MAX_SAMPLES,
    extract_ced_features,
    extract_clap_features,
    resample_48k_to_16k,
    trim_and_clamp_48k,
)
from app.fingerprint import MIN_FP_OVERLAP, compute_fp_similarity
from app.inference import (
    CED_MAX_FRAMES,
    CED_MIN_TAIL_FRAMES,
    CED_STRIDE_FRAMES,
    CLAP_MIN_TAIL_SAMPLES,
    CLAP_STRIDE_SAMPLES,
)
from app.windowing import compute_window_starts

SEED = 42


def file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest for an artifact file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def extract_clip_window_embeddings(
    wav_48k: np.ndarray,
    ced_sess: Any,
    clap_sess: Any,
    max_seconds: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-window CED (N_ced, 384) and CLAP (N_clap, 512) embeddings.

    Uses the exact same windowing geometry as production inference (`app.inference`)
    to prevent train-serving skew.
    """
    trimmed = trim_and_clamp_48k(wav_48k, max_duration_s=max_seconds)
    wav_16k = resample_48k_to_16k(trimmed)

    ced_in = extract_ced_features(wav_16k)
    t_frames = ced_in.shape[-1]
    if t_frames <= CED_MAX_FRAMES:
        ced_windows = [ced_in]
    else:
        ced_starts = compute_window_starts(
            total_len=t_frames,
            window_len=CED_MAX_FRAMES,
            stride=CED_STRIDE_FRAMES,
            min_tail_delta=CED_MIN_TAIL_FRAMES,
        )
        ced_windows = [
            np.ascontiguousarray(ced_in[:, :, s : s + CED_MAX_FRAMES]) for s in ced_starts
        ]

    ced_in_name = ced_sess.get_inputs()[0].name
    ced_out_name = ced_sess.get_outputs()[0].name
    ced_embs = np.stack(
        [
            ced_sess.run([ced_out_name], {ced_in_name: w})[0][0].astype(np.float32)
            for w in ced_windows
        ]
    )

    if trimmed.size <= CLAP_MAX_SAMPLES:
        clap_chunks = [trimmed]
    else:
        clap_starts = compute_window_starts(
            total_len=trimmed.size,
            window_len=CLAP_MAX_SAMPLES,
            stride=CLAP_STRIDE_SAMPLES,
            min_tail_delta=CLAP_MIN_TAIL_SAMPLES,
        )
        clap_chunks = [trimmed[s : s + CLAP_MAX_SAMPLES] for s in clap_starts]

    clap_in_name = clap_sess.get_inputs()[0].name
    clap_out_name = clap_sess.get_outputs()[0].name
    clap_embs = np.stack(
        [
            clap_sess.run([clap_out_name], {clap_in_name: extract_clap_features(c)})[0][0].astype(
                np.float32
            )
            for c in clap_chunks
        ]
    )
    return ced_embs, clap_embs


def assign_acoustic_groups(
    fingerprints: Sequence[Sequence[int]],
    similarity_thresh: float = 0.85,
) -> np.ndarray:
    """Cluster near-duplicate clips via Chromaprint similarity to prevent CV fold leakage."""
    n = len(fingerprints)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        if len(fingerprints[i]) < MIN_FP_OVERLAP:
            continue
        for j in range(i + 1, n):
            if len(fingerprints[j]) < MIN_FP_OVERLAP:
                continue
            if compute_fp_similarity(fingerprints[i], fingerprints[j]) >= similarity_thresh:
                _union(i, j)

    return np.array([_find(i) for i in range(n)], dtype=int)


def flatten_windows_with_weights(
    clip_windows: Sequence[np.ndarray],
    labels: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand per-clip window matrices into flat (X, y, sample_weight) arrays.

    Each clip contributes total weight 1.0 split evenly across its windows so longer
    clips do not dominate logistic regression optimization.
    """
    x_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    w_rows: list[float] = []
    for mats, label in zip(clip_windows, labels, strict=True):
        n_win = max(1, mats.shape[0])
        weight = 1.0 / float(n_win)
        for row in mats:
            x_rows.append(row)
            y_rows.append(int(label))
            w_rows.append(weight)
    return (
        np.stack(x_rows).astype(np.float64),
        np.asarray(y_rows, dtype=int),
        np.asarray(w_rows, dtype=np.float64),
    )


def fit_window_probe(
    clip_windows: Sequence[np.ndarray],
    labels: Sequence[int],
    c_val: float,
    seed: int = SEED,
) -> tuple[StandardScaler, LogisticRegression]:
    """Fit StandardScaler + balanced LogisticRegression on individual 10s window embeddings."""
    X_flat, y_flat, sample_weight = flatten_windows_with_weights(clip_windows, labels)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat)
    clf = LogisticRegression(
        C=c_val,
        class_weight="balanced",
        max_iter=2000,
        random_state=seed,
    )
    clf.fit(X_scaled, y_flat, sample_weight=sample_weight)
    return scaler, clf


def predict_clip_max_proba(
    scaler: StandardScaler,
    clf: LogisticRegression,
    clip_windows: Sequence[np.ndarray],
    platt_a: float = 1.0,
    platt_b: float = 0.0,
) -> np.ndarray:
    """Compute clip-level max probability across windows (matching production inference)."""
    probs = np.zeros(len(clip_windows), dtype=np.float64)
    coef = clf.coef_[0]
    intercept = float(clf.intercept_[0])
    for idx, mats in enumerate(clip_windows):
        z = scaler.transform(mats.astype(np.float64))
        logits = z @ coef + intercept
        calibrated = np.clip(platt_a * logits + platt_b, -60.0, 60.0)
        win_probs = 1.0 / (1.0 + np.exp(-calibrated))
        probs[idx] = float(np.max(win_probs))
    return probs


def fit_platt_calibrator(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    seed: int = SEED,
) -> tuple[float, float]:
    """Fit 1D Platt scaling parameters (a, b) on out-of-fold logits.

    Returns (a, b) such that calibrated_logit = a * raw_logit + b.
    """
    clipped = np.clip(oof_probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    cal = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    cal.fit(logits, y_true)
    return float(cal.coef_[0][0]), float(cal.intercept_[0])


def export_linear_probe_params(
    scaler: StandardScaler,
    clf: LogisticRegression,
    platt_a: float = 1.0,
    platt_b: float = 0.0,
) -> dict[str, Any]:
    """Serialize StandardScaler + LogisticRegression (with optional Platt calibration) for JSON."""
    raw_coef = np.asarray(clf.coef_[0], dtype=np.float64)
    raw_intercept = float(clf.intercept_[0])
    return {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": (platt_a * raw_coef).tolist(),
        "intercept": float(platt_a * raw_intercept + platt_b),
    }


def calibration_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Compute Brier score and binary log-loss for probability calibration tracking."""
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return {
        "brier_score": round(float(brier_score_loss(y_true, clipped)), 4),
        "log_loss": round(float(log_loss(y_true, clipped, labels=[0, 1])), 4),
    }
