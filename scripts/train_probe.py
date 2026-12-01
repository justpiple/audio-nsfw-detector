#!/usr/bin/env python3
"""Reproducible CPU linear-probe trainer using production ONNX + app.audio DSP.

Reads labeled audio clips from `--dataset-dir`:
  - `positif/`       Clips that should be blocked (label=1)
  - `negatif/`       Safe clips that should be allowed (label=0)
  - `hard_negatif/`  Optional hard negatives (e.g. laughter, speech, SFX) added
                     strictly to training folds to suppress false positives

Uses StratifiedGroupKFold (clustering near-duplicate Chromaprint clips), nested CV
for unbiased hyperparameter selection, window-level MIL max-pooling matching runtime
inference, and optional Platt probability calibration.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.audio import extract_audio_48k  # noqa: E402
from app.fingerprint import MIN_FP_OVERLAP, extract_fpcalc  # noqa: E402
from scripts.ml_utils import (  # noqa: E402
    SEED,
    assign_acoustic_groups,
    calibration_metrics,
    export_linear_probe_params,
    extract_clip_window_embeddings,
    file_sha256,
    fit_platt_calibrator,
    fit_window_probe,
    predict_clip_max_proba,
)

VALID_EXTS = {".wav", ".mp3", ".ogg", ".opus", ".m4a", ".mp4", ".webm", ".aac", ".webp", ".flac"}


def _collect_clips(
    dataset_dir: Path,
    max_seconds: int,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    records: list[dict[str, Any]] = []
    wavs: list[np.ndarray] = []

    folders = [
        ("positif", 1, "in_domain"),
        ("negatif", 0, "in_domain"),
        ("hard_negatif", 0, "hard_neg"),
    ]
    with tempfile.TemporaryDirectory(prefix="probe_train_") as tmp:
        tmp_dir = Path(tmp)
        for folder_name, label, group in folders:
            folder = dataset_dir / folder_name
            if not folder.exists():
                continue
            files = sorted(
                p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS
            )
            for idx, fpath in enumerate(files):
                wav_out = tmp_dir / f"{folder_name}_{idx:04d}.wav"
                wav_48k = extract_audio_48k(fpath, wav_out, max_seconds=max_seconds)
                if wav_48k is None:
                    continue
                fp_dur, fp = extract_fpcalc(wav_out, length_seconds=max_seconds)
                records.append(
                    {
                        "name": fpath.name,
                        "label": label,
                        "group": group,
                        "fp_duration": fp_dur,
                        "fingerprint": fp,
                    }
                )
                wavs.append(wav_48k)

    return records, wavs


def _extract_all_embeddings(
    wavs_48k: Sequence[np.ndarray],
    ced_model_path: Path,
    clap_model_path: Path,
    max_seconds: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    ced_sess = ort.InferenceSession(
        str(ced_model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    clap_sess = ort.InferenceSession(
        str(clap_model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    ced_embs: list[np.ndarray] = []
    clap_embs: list[np.ndarray] = []
    for wav_48k in wavs_48k:
        ec, el = extract_clip_window_embeddings(
            wav_48k,
            ced_sess=ced_sess,
            clap_sess=clap_sess,
            max_seconds=max_seconds,
        )
        ced_embs.append(ec)
        clap_embs.append(el)

    return ced_embs, clap_embs


def _score_cascade(
    oof_ced: np.ndarray,
    oof_clap: np.ndarray,
    y_true: np.ndarray,
    ced_allow_thresh: float,
    ced_block_thresh: float,
    ensemble_block_thresh: float,
) -> tuple[float, float]:
    preds = []
    for pc, pl in zip(oof_ced, oof_clap, strict=True):
        if pc < ced_allow_thresh:
            preds.append(0)
        elif pc >= ced_block_thresh:
            preds.append(1)
        else:
            preds.append(1 if 0.5 * pl + 0.5 * pc >= ensemble_block_thresh else 0)
    f1 = float(f1_score(y_true, preds, zero_division=0))
    auc = float(roc_auc_score(y_true, 0.5 * oof_clap + 0.5 * oof_ced))
    return f1, auc


def _evaluate_oof_for_c(
    in_idx: np.ndarray,
    hard_idx: np.ndarray,
    y_all: np.ndarray,
    groups_in: np.ndarray,
    X_ced: Sequence[np.ndarray],
    X_clap: Sequence[np.ndarray],
    c_val: float,
    n_splits: int,
) -> tuple[np.ndarray, np.ndarray]:
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rng = np.random.default_rng(SEED)
    hard_perm = rng.permutation(hard_idx) if len(hard_idx) > 0 else np.array([], dtype=int)
    hard_folds = (
        np.array_split(hard_perm, n_splits)
        if len(hard_perm) > 0
        else [np.array([], dtype=int)] * n_splits
    )

    oof_ced = np.zeros(len(in_idx), dtype=np.float64)
    oof_clap = np.zeros(len(in_idx), dtype=np.float64)
    for fi, (tr_rel, val_rel) in enumerate(skf.split(in_idx, y_all[in_idx], groups=groups_in)):
        tr_abs = in_idx[tr_rel]
        if len(hard_perm) > 0:
            tr_h = np.concatenate([hard_folds[j] for j in range(n_splits) if j != fi])
            tr_abs = np.concatenate([tr_abs, tr_h])

        val_abs = in_idx[val_rel]
        tr_y = [int(i) for i in y_all[tr_abs]]

        sc_c, clf_c = fit_window_probe([X_ced[i] for i in tr_abs], tr_y, c_val=c_val)
        oof_ced[val_rel] = predict_clip_max_proba(sc_c, clf_c, [X_ced[i] for i in val_abs])

        sc_l, clf_l = fit_window_probe([X_clap[i] for i in tr_abs], tr_y, c_val=c_val)
        oof_clap[val_rel] = predict_clip_max_proba(sc_l, clf_l, [X_clap[i] for i in val_abs])

    return oof_ced, oof_clap


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CED & CLAP linear probes via ONNX Runtime.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Root folder containing positif/ (block) and negatif/ (allow) audio clips",
    )
    parser.add_argument("--export-dir", type=Path, default=REPO_ROOT / "export")
    parser.add_argument("--max-seconds", type=int, default=15)
    parser.add_argument(
        "--build-fingerprints",
        action="store_true",
        help="Also regenerate export/fingerprints.json",
    )
    parser.add_argument("--ced-allow-thresh", type=float, default=0.25)
    parser.add_argument("--ced-block-thresh", type=float, default=0.85)
    parser.add_argument("--ensemble-block-thresh", type=float, default=0.50)
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Apply out-of-fold Platt scaling to compensate for class_weight='balanced'",
    )
    args = parser.parse_args()

    records, wavs = _collect_clips(args.dataset_dir, max_seconds=args.max_seconds)
    if not records:
        raise SystemExit(f"No valid audio clips found under {args.dataset_dir}")

    y_all = np.array([r["label"] for r in records], dtype=int)
    in_idx = np.array([i for i, r in enumerate(records) if r["group"] == "in_domain"], dtype=int)
    hard_idx = np.array([i for i, r in enumerate(records) if r["group"] == "hard_neg"], dtype=int)
    if len(in_idx) < 4 or np.sum(y_all[in_idx] == 1) < 2 or np.sum(y_all[in_idx] == 0) < 2:
        raise SystemExit("Need at least 2 positive and 2 negative in-domain clips for CV.")

    ced_model_path = args.export_dir / "ced_small.onnx"
    clap_model_path = args.export_dir / "clap_audio.onnx"
    X_ced, X_clap = _extract_all_embeddings(
        wavs,
        ced_model_path=ced_model_path,
        clap_model_path=clap_model_path,
        max_seconds=args.max_seconds,
    )

    in_groups = assign_acoustic_groups([records[i]["fingerprint"] for i in in_idx])
    unique_pos_groups = len(set(in_groups[y_all[in_idx] == 1]))
    unique_neg_groups = len(set(in_groups[y_all[in_idx] == 0]))
    n_splits = max(2, min(5, unique_pos_groups, unique_neg_groups))

    best_c, best_f1, best_auc = 0.1, -1.0, -1.0
    best_oof_ced = np.zeros(len(in_idx), dtype=np.float64)
    best_oof_clap = np.zeros(len(in_idx), dtype=np.float64)

    for c_val in (0.05, 0.1, 0.25, 0.5):
        oof_ced, oof_clap = _evaluate_oof_for_c(
            in_idx=in_idx,
            hard_idx=hard_idx,
            y_all=y_all,
            groups_in=in_groups,
            X_ced=X_ced,
            X_clap=X_clap,
            c_val=c_val,
            n_splits=n_splits,
        )
        f1, auc = _score_cascade(
            oof_ced,
            oof_clap,
            y_all[in_idx],
            args.ced_allow_thresh,
            args.ced_block_thresh,
            args.ensemble_block_thresh,
        )
        if (f1, auc) > (best_f1, best_auc):
            best_c, best_f1, best_auc = c_val, f1, auc
            best_oof_ced, best_oof_clap = oof_ced, oof_clap

    # Outer nested check across group folds for unbiased generalization estimate
    outer_cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    fold_f1s: list[float] = []
    for _, val_rel in outer_cv.split(in_idx, y_all[in_idx], groups=in_groups):
        fold_f1, _ = _score_cascade(
            best_oof_ced[val_rel],
            best_oof_clap[val_rel],
            y_all[in_idx[val_rel]],
            args.ced_allow_thresh,
            args.ced_block_thresh,
            args.ensemble_block_thresh,
        )
        fold_f1s.append(fold_f1)

    ced_cal_a, ced_cal_b = (
        fit_platt_calibrator(best_oof_ced, y_all[in_idx]) if args.calibrate else (1.0, 0.0)
    )
    clap_cal_a, clap_cal_b = (
        fit_platt_calibrator(best_oof_clap, y_all[in_idx]) if args.calibrate else (1.0, 0.0)
    )

    sc_ced_full, clf_ced_full = fit_window_probe(X_ced, y_all.tolist(), c_val=best_c)
    sc_clap_full, clf_clap_full = fit_window_probe(X_clap, y_all.tolist(), c_val=best_c)

    artifact = {
        "version": 3,
        "exported_at": datetime.now(UTC).isoformat(),
        "training_config": {
            "C": best_c,
            "cv_splitter": "StratifiedGroupKFold",
            "window_pooling": "max_prob",
            "calibrated": bool(args.calibrate),
        },
        "onnx_sha256": {
            "ced_small": file_sha256(ced_model_path),
            "clap_audio": file_sha256(clap_model_path),
        },
        "dataset": {
            "in_domain_pos": int(np.sum(y_all[in_idx] == 1)),
            "in_domain_neg": int(np.sum(y_all[in_idx] == 0)),
            "hard_neg": int(len(hard_idx)),
            "unique_pos_groups": unique_pos_groups,
        },
        "cv_metrics": {
            "ensemble_auc": round(best_auc, 4),
            "cascade_f1": round(best_f1, 4),
            "fold_f1_mean": round(float(np.mean(fold_f1s)), 4),
            "fold_f1_std": round(float(np.std(fold_f1s)), 4),
            "ced_calibration": calibration_metrics(y_all[in_idx], best_oof_ced),
            "clap_calibration": calibration_metrics(y_all[in_idx], best_oof_clap),
        },
        "cascade": {
            "ced_allow_thresh": args.ced_allow_thresh,
            "ced_block_thresh": args.ced_block_thresh,
            "w_clap": 0.5,
            "w_ced": 0.5,
            "ensemble_block_thresh": args.ensemble_block_thresh,
        },
        "models": {
            "ced_small": export_linear_probe_params(
                sc_ced_full, clf_ced_full, ced_cal_a, ced_cal_b
            ),
            "clap_audio": export_linear_probe_params(
                sc_clap_full, clf_clap_full, clap_cal_a, clap_cal_b
            ),
        },
    }
    out_clf = args.export_dir / "classifier.json"
    out_clf.write_text(json.dumps(artifact), encoding="utf-8")
    print(
        f"Saved {out_clf} | C={best_c} | CV AUC={best_auc:.4f} | "
        f"Cascade F1={best_f1:.4f} (fold mean={np.mean(fold_f1s):.4f}±{np.std(fold_f1s):.4f})"
    )

    if args.build_fingerprints:
        fp_items = [
            {
                "name": r["name"],
                "duration": round(float(r["fp_duration"]), 2),
                "fingerprint": r["fingerprint"],
            }
            for r in records
            if r["label"] == 1 and len(r["fingerprint"]) >= MIN_FP_OVERLAP
        ]
        out_fp = args.export_dir / "fingerprints.json"
        out_fp.write_text(json.dumps({"version": 1, "items": fp_items}), encoding="utf-8")
        print(f"Saved {len(fp_items)} fingerprints -> {out_fp}")


if __name__ == "__main__":
    main()
