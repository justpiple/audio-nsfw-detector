"""Unit tests for windowing consistency, LinearProbe sklearn parity, and CV grouping."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from app.inference import (
    CED_MAX_FRAMES,
    CED_MIN_TAIL_FRAMES,
    CED_STRIDE_FRAMES,
    LinearProbe,
)
from app.windowing import compute_window_starts
from scripts.ml_utils import assign_acoustic_groups, export_linear_probe_params


def test_compute_window_starts_avoids_duplicate_15s_tail_window():
    assert compute_window_starts(500, CED_MAX_FRAMES, CED_STRIDE_FRAMES, CED_MIN_TAIL_FRAMES) == [0]
    assert compute_window_starts(1000, CED_MAX_FRAMES, CED_STRIDE_FRAMES, CED_MIN_TAIL_FRAMES) == [
        0
    ]
    # 15s @ 16 kHz = 1501 frames: shifts 500 -> 501 instead of running [0, 500, 501]
    starts_15s = compute_window_starts(
        1501,
        CED_MAX_FRAMES,
        CED_STRIDE_FRAMES,
        CED_MIN_TAIL_FRAMES,
    )
    assert starts_15s == [0, 501]
    assert starts_15s[1] <= starts_15s[0] + CED_MAX_FRAMES

    # 12s @ 16 kHz = 1201 frames: needs second window at 201
    assert compute_window_starts(
        1201,
        CED_MAX_FRAMES,
        CED_STRIDE_FRAMES,
        CED_MIN_TAIL_FRAMES,
    ) == [0, 201]


def test_linear_probe_matches_sklearn_predict_proba_exactly():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(40, 16))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.0).astype(int)

    scaler = StandardScaler()
    clf = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(scaler.fit_transform(X), y)

    probe = LinearProbe(export_linear_probe_params(scaler, clf))
    sklearn_probs = clf.predict_proba(scaler.transform(X))[:, 1]
    probe_probs = np.array([probe.predict_proba(row) for row in X])
    assert np.allclose(probe_probs, sklearn_probs, atol=1e-12)


def test_assign_acoustic_groups_clusters_near_duplicate_fingerprints():
    fp_a1 = [0x11111111 + i for i in range(12)]
    fp_a2 = [0x11111111 + i for i in range(12)]
    fp_b = [0x99999999 - i * 12345 for i in range(12)]
    fp_short = [1, 2, 3]

    groups = assign_acoustic_groups([fp_a1, fp_b, fp_a2, fp_short], similarity_thresh=0.85)
    assert groups[0] == groups[2]
    assert groups[0] != groups[1]
    assert groups[3] != groups[0]
    assert groups[3] != groups[1]


def test_compute_window_starts_validates_inputs():
    with pytest.raises(ValueError):
        compute_window_starts(100, window_len=0, stride=10)
    with pytest.raises(ValueError):
        compute_window_starts(100, window_len=10, stride=0)
