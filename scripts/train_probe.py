#!/usr/bin/env python3
"""Reproducible CPU linear-probe trainer using production ONNX + app.audio DSP.

Reads labeled audio clips from `--dataset-dir`:
  - `positif/`       Clips that should be blocked (label=1)
  - `negatif/`       Safe clips that should be allowed (label=0)
  - `hard_negatif/`  Optional hard negatives (e.g. laughter, speech, SFX) added
                     strictly to training folds to suppress false positives

Trains StandardScaler + LogisticRegression heads on frozen embeddings from
`export/ced_small.onnx` and `export/clap_audio.onnx`.

Example:
    python scripts/train_probe.py --dataset-dir ./dataset --export-dir ./export
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.audio import (  # noqa: E402
    CLAP_MAX_SAMPLES,
    extract_audio_48k,
    extract_ced_features,
    extract_clap_features,
    resample_48k_to_16k,
    trim_and_clamp_48k,
)
from app.fingerprint import MIN_FP_OVERLAP, extract_fpcalc  # noqa: E402
from app.inference import CED_MAX_FRAMES  # noqa: E402

VALID_EXTS = {".wav", ".mp3", ".ogg", ".opus", ".m4a", ".mp4", ".webm", ".aac", ".webp", ".flac"}
SEED = 42


def _collect_clips(
    dataset_dir: Path,
    max_seconds: int,
) -> Tuple[List[Dict[str, Any]], List[np.ndarray]]:
    records: List[Dict[str, Any]] = []
    wavs: List[np.ndarray] = []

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
                fp_dur, fp = (0.0, [])
                if label == 1:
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
) -> Tuple[np.ndarray, np.ndarray]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    ced_sess = ort.InferenceSession(str(ced_model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    clap_sess = ort.InferenceSession(str(clap_model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    ced_in_name = ced_sess.get_inputs()[0].name
    clap_in_name = clap_sess.get_inputs()[0].name

    ced_embs, clap_embs = [], []
    for wav_48k in wavs_48k:
        trimmed = trim_and_clamp_48k(wav_48k, max_duration_s=max_seconds)
        wav_16k = resample_48k_to_16k(trimmed)
        ced_in = extract_ced_features(wav_16k)
        t_frames = ced_in.shape[-1]
        if t_frames <= CED_MAX_FRAMES:
            ced_wins = [ced_in]
        else:
            starts = list(range(0, t_frames - CED_MAX_FRAMES, CED_MAX_FRAMES // 2))
            starts.append(t_frames - CED_MAX_FRAMES)
            ced_wins = [np.ascontiguousarray(ced_in[:, :, s : s + CED_MAX_FRAMES]) for s in dict.fromkeys(starts)]
        ced_emb = np.mean([ced_sess.run(None, {ced_in_name: w})[0][0] for w in ced_wins], axis=0)

        if trimmed.size <= CLAP_MAX_SAMPLES:
            clap_chunks = [trimmed]
        else:
            starts = list(range(0, trimmed.size - CLAP_MAX_SAMPLES, CLAP_MAX_SAMPLES // 2))
            starts.append(trimmed.size - CLAP_MAX_SAMPLES)
            clap_chunks = [trimmed[s : s + CLAP_MAX_SAMPLES] for s in dict.fromkeys(starts)]
        clap_emb = np.mean(
            [clap_sess.run(None, {clap_in_name: extract_clap_features(c)})[0][0] for c in clap_chunks],
            axis=0,
        )
        ced_embs.append(ced_emb.astype(np.float32))
        clap_embs.append(clap_emb.astype(np.float32))

    return np.stack(ced_embs), np.stack(clap_embs)


def _fit_probe(X: np.ndarray, y: np.ndarray, c_val: float) -> Dict[str, Any]:
    scaler = StandardScaler()
    clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000, random_state=SEED)
    clf.fit(scaler.fit_transform(X), y)
    return {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
    }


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
    parser.add_argument("--build-fingerprints", action="store_true", help="Also regenerate export/fingerprints.json")
    parser.add_argument("--ced-allow-thresh", type=float, default=0.25)
    parser.add_argument("--ced-block-thresh", type=float, default=0.85)
    parser.add_argument("--ensemble-block-thresh", type=float, default=0.50)
    args = parser.parse_args()

    records, wavs = _collect_clips(args.dataset_dir, max_seconds=args.max_seconds)
    if not records:
        raise SystemExit(f"No valid audio clips found under {args.dataset_dir}")

    y_all = np.array([r["label"] for r in records], dtype=int)
    in_idx = np.array([i for i, r in enumerate(records) if r["group"] == "in_domain"], dtype=int)
    hard_idx = np.array([i for i, r in enumerate(records) if r["group"] == "hard_neg"], dtype=int)
    if len(in_idx) < 4 or np.sum(y_all[in_idx] == 1) < 2 or np.sum(y_all[in_idx] == 0) < 2:
        raise SystemExit("Need at least 2 positive and 2 negative in-domain clips for CV.")

    X_ced, X_clap = _extract_all_embeddings(
        wavs,
        ced_model_path=args.export_dir / "ced_small.onnx",
        clap_model_path=args.export_dir / "clap_audio.onnx",
        max_seconds=args.max_seconds,
    )

    n_splits = min(5, int(min(np.sum(y_all[in_idx] == 0), np.sum(y_all[in_idx] == 1))))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    hard_folds = np.array_split(hard_idx, n_splits) if len(hard_idx) > 0 else [np.array([], dtype=int)] * n_splits

    best_c, best_f1, best_auc = 0.1, -1.0, -1.0
    for c_val in (0.05, 0.1, 0.25, 0.5):
        oof_ced = np.zeros(len(in_idx), dtype=np.float64)
        oof_clap = np.zeros(len(in_idx), dtype=np.float64)
        for fi, (tr_rel, val_rel) in enumerate(skf.split(in_idx, y_all[in_idx])):
            tr_abs = in_idx[tr_rel]
            if len(hard_idx) > 0:
                tr_h = np.concatenate([hard_folds[j] for j in range(n_splits) if j != fi])
                tr_abs = np.concatenate([tr_abs, tr_h])

            for mat, oof in [(X_ced, oof_ced), (X_clap, oof_clap)]:
                sc = StandardScaler()
                clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000, random_state=SEED)
                clf.fit(sc.fit_transform(mat[tr_abs]), y_all[tr_abs])
                oof[val_rel] = clf.predict_proba(sc.transform(mat[in_idx[val_rel]]))[:, 1]

        preds = []
        for pc, pl in zip(oof_ced, oof_clap, strict=True):
            if pc < args.ced_allow_thresh:
                preds.append(0)
            elif pc >= args.ced_block_thresh:
                preds.append(1)
            else:
                preds.append(1 if 0.5 * pl + 0.5 * pc >= args.ensemble_block_thresh else 0)
        f1 = float(f1_score(y_all[in_idx], preds, zero_division=0))
        auc = float(roc_auc_score(y_all[in_idx], 0.5 * oof_clap + 0.5 * oof_ced))
        if (f1, auc) > (best_f1, best_auc):
            best_c, best_f1, best_auc = c_val, f1, auc

    artifact = {
        "version": 2,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "training_config": {"C": best_c},
        "dataset": {
            "in_domain_pos": int(np.sum(y_all[in_idx] == 1)),
            "in_domain_neg": int(np.sum(y_all[in_idx] == 0)),
            "hard_neg": int(len(hard_idx)),
        },
        "cv_metrics": {
            "ensemble_auc": round(best_auc, 4),
            "cascade_f1": round(best_f1, 4),
        },
        "cascade": {
            "ced_allow_thresh": args.ced_allow_thresh,
            "ced_block_thresh": args.ced_block_thresh,
            "w_clap": 0.5,
            "w_ced": 0.5,
            "ensemble_block_thresh": args.ensemble_block_thresh,
        },
        "models": {
            "ced_small": _fit_probe(X_ced, y_all, best_c),
            "clap_audio": _fit_probe(X_clap, y_all, best_c),
        },
    }
    out_clf = args.export_dir / "classifier.json"
    out_clf.write_text(json.dumps(artifact), encoding="utf-8")
    print(f"Saved {out_clf} | C={best_c} | CV AUC={best_auc:.4f} | Cascade F1={best_f1:.4f}")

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
