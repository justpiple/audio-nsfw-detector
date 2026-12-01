#!/usr/bin/env python3
"""Full dataset curation, nested CV ablation benchmark, DSP parity check, and artifact export.

Designed for GPU/CPU training runs (e.g. Google Colab T4 or workstation):
1. Loads in-domain seed clips from `--seed-dir/{positif,negatif}`
2. Curates public datasets transcoded via Opus voice-note codec (`libopus` 24 kbps)
3. Clusters near-duplicate Chromaprint seed clips into acoustic groups and runs
   strict anti-leakage Nested StratifiedGroupKFold CV (augmentations inside train folds only)
4. Runs ablation across datasets, regularization C, and cascade thresholds with
   window-level max-pooling matching production inference (`app.inference`)
5. Evaluates calibration (Brier score, log-loss) with optional Platt scaling
6. Verifies pure-NumPy DSP parity against HuggingFace preprocessors (< 1e-3 drift)
7. Exports classifier.json (with ONNX SHA-256 metadata), fingerprints.json, and eval_report.json
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.audio import (  # noqa: E402
    CLAP_MAX_SAMPLES,
    CLAP_SAMPLE_RATE,
    extract_ced_features,
    extract_clap_features,
    normalize_pcm,
    resample_48k_to_16k,
    trim_and_clamp_48k,
)
from app.fingerprint import MIN_FP_OVERLAP, extract_fpcalc  # noqa: E402
from scripts.export_models import export_ced_from_hf, export_clap_from_hf  # noqa: E402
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


@dataclass
class ClipRecord:
    clip_id: str
    name: str
    wav_path: Path
    label: int  # 1 = block/disruptive, 0 = allow/safe
    group: str  # seed_pos, seed_neg, id_speech, hard_neg_nonverbal, esc50, ext_pos
    wav_48k: np.ndarray
    fingerprint: list[int]
    fp_duration: float = 0.0


def decode_to_wav48k(
    src_path: Path,
    dst_wav: Path,
    opus_transcode: bool = False,
    opus_bitrate: str = "24k",
    extra_af: str | None = None,
    max_seconds: int = 15,
) -> bool:
    """Decode an audio/video file (optionally through libopus) to mono 48 kHz WAV."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    if opus_transcode:
        with tempfile.TemporaryDirectory() as tmp:
            ogg_path = Path(tmp) / "transcode.ogg"
            cmd1 = [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_path),
                "-vn",
                "-ac",
                "1",
                "-t",
                str(max_seconds),
            ]
            if extra_af:
                cmd1 += ["-af", extra_af]
            cmd1 += ["-c:a", "libopus", "-b:a", opus_bitrate, str(ogg_path)]
            r1 = subprocess.run(cmd1, capture_output=True)
            if r1.returncode != 0 or not ogg_path.exists():
                return False
            cmd2 = [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(ogg_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(CLAP_SAMPLE_RATE),
                "-t",
                str(max_seconds),
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
                str(dst_wav),
            ]
            r2 = subprocess.run(cmd2, capture_output=True)
            return r2.returncode == 0 and dst_wav.exists() and dst_wav.stat().st_size > 1000

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(CLAP_SAMPLE_RATE),
        "-t",
        str(max_seconds),
    ]
    if extra_af:
        cmd += ["-af", extra_af]
    cmd += ["-c:a", "pcm_s16le", "-f", "wav", str(dst_wav)]
    res = subprocess.run(cmd, capture_output=True)
    return res.returncode == 0 and dst_wav.exists() and dst_wav.stat().st_size > 1000


def read_wav48k(path: Path) -> np.ndarray:
    """Read a 48 kHz WAV file using production PCM normalization."""
    sr, data = wavfile.read(path)
    if sr != CLAP_SAMPLE_RATE:
        raise ValueError(f"Expected {CLAP_SAMPLE_RATE} Hz, got {sr}")
    return normalize_pcm(data)


def load_seed_dataset(seed_dir: Path, work_dir: Path) -> list[ClipRecord]:
    """Load labeled in-domain clips from `<seed_dir>/{positif,negatif}` with fingerprints."""
    records: list[ClipRecord] = []
    for folder_name, group, label in [("positif", "seed_pos", 1), ("negatif", "seed_neg", 0)]:
        folder = seed_dir / folder_name
        if not folder.exists():
            raise FileNotFoundError(f"Expected folder not found: {folder}")
        files = sorted(
            p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS
        )
        wav_dir = work_dir / "wav" / group
        for idx, fpath in enumerate(files):
            wav_path = wav_dir / f"{group}_{idx:03d}.wav"
            if decode_to_wav48k(fpath, wav_path, opus_transcode=False):
                fp_dur, fp = extract_fpcalc(wav_path, length_seconds=15)
                records.append(
                    ClipRecord(
                        clip_id=f"{group}:{idx:03d}",
                        name=f"{group}_{idx:03d}{fpath.suffix.lower()}",
                        wav_path=wav_path,
                        label=label,
                        group=group,
                        wav_48k=read_wav48k(wav_path),
                        fingerprint=fp,
                        fp_duration=fp_dur,
                    )
                )
    return records


def save_hf_audio_bytes(audio_obj: Any, dst_path: Path) -> bool:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(audio_obj, dict):
        raw_bytes = audio_obj.get("bytes")
        if raw_bytes:
            dst_path.write_bytes(raw_bytes)
            return True
        src_p = audio_obj.get("path")
        if src_p and Path(src_p).exists():
            dst_path.write_bytes(Path(src_p).read_bytes())
            return True
    return False


def load_public_datasets(work_dir: Path, rng: random.Random) -> list[ClipRecord]:
    import pyarrow.parquet as pq
    from datasets import Audio, load_dataset

    records: list[ClipRecord] = []

    # 1. Deeply Nonverbal Vocalization Dataset (GitHub)
    deeply_dir = work_dir / "deeply_nv"
    if not deeply_dir.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "-q",
                "https://github.com/deeplyinc/Nonverbal-Vocalization-Dataset.git",
                str(deeply_dir),
            ],
            check=True,
        )
    deeply_neg_classes = {
        "screaming",
        "laughing",
        "crying",
        "yawning",
        "coughing",
        "sneezing",
        "sighing",
    }
    deeply_pos_classes = {"moaning"}
    ds_root = deeply_dir / "dataset"
    for cdir in sorted(ds_root.iterdir()):
        if not cdir.is_dir():
            continue
        cname = cdir.name.lower()
        is_neg = any(k in cname for k in deeply_neg_classes)
        is_pos = any(k in cname for k in deeply_pos_classes)
        if not (is_neg or is_pos):
            continue
        files = [
            p for p in cdir.rglob("*") if p.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg"}
        ]
        rng.shuffle(files)
        limit = 12 if is_neg else 15
        group = "hard_neg_nonverbal" if is_neg else "ext_pos"
        label = 0 if is_neg else 1
        taken = 0
        for fpath in files:
            wav_path = work_dir / "wav" / group / f"deeply_{cname}_{taken:03d}.wav"
            if decode_to_wav48k(fpath, wav_path, opus_transcode=True, opus_bitrate="24k"):
                records.append(
                    ClipRecord(
                        clip_id=f"deeply:{cname}:{taken:03d}",
                        name=f"deeply:{cname}:{fpath.name}",
                        wav_path=wav_path,
                        label=label,
                        group=group,
                        wav_48k=read_wav48k(wav_path),
                        fingerprint=[],
                    )
                )
                taken += 1
            if taken >= limit:
                break

    # 2. maxF6YsK/non_speech_human_sounds
    print("Loading maxF6YsK/non_speech_human_sounds...")
    ds_nonsp = load_dataset("maxF6YsK/non_speech_human_sounds", split="train")
    ds_nonsp = ds_nonsp.cast_column("audioFile", Audio(decode=False))
    neg_types = {
        "Laughing",
        "Crying",
        "Screaming",
        "Shouting",
        "Coughing",
        "Sneezing",
        "Yawning",
        "Sighing",
        "Sobbing",
        "Cheering",
        "Clearing throat",
    }
    pos_types = {"Moaning", "Groaning"}
    for i, row in enumerate(ds_nonsp):
        stype = str(row.get("soundType", ""))
        if stype in neg_types:
            group, label = "hard_neg_nonverbal", 0
        elif stype in pos_types:
            group, label = "ext_pos", 1
        else:
            continue
        raw_tmp = work_dir / "raw" / "nonsp" / f"{i:03d}.bin"
        if not save_hf_audio_bytes(row["audioFile"], raw_tmp):
            continue
        wav_path = work_dir / "wav" / group / f"nonsp_{stype}_{i:03d}.wav"
        if decode_to_wav48k(raw_tmp, wav_path, opus_transcode=True, opus_bitrate="24k"):
            records.append(
                ClipRecord(
                    clip_id=f"nonsp:{i:03d}",
                    name=f"nonsp:{stype}:{i:03d}",
                    wav_path=wav_path,
                    label=label,
                    group=group,
                    wav_48k=read_wav48k(wav_path),
                    fingerprint=[],
                )
            )

    # 3. lmms-lab-audio/vocalsound
    print("Streaming lmms-lab-audio/vocalsound...")
    ds_vs = load_dataset("lmms-lab-audio/vocalsound", split="val", streaming=True)
    ds_vs = ds_vs.cast_column("audio", Audio(decode=False))
    vs_counts: dict[str, int] = {}
    for i, row in enumerate(ds_vs):
        if i >= 400:
            break
        ans = str(row.get("answer", "unknown")).lower()
        if vs_counts.get(ans, 0) >= 12:
            if len(vs_counts) >= 6 and all(v >= 12 for v in vs_counts.values()):
                break
            continue
        raw_tmp = work_dir / "raw" / "vocalsound" / f"{i:04d}.bin"
        if not save_hf_audio_bytes(row["audio"], raw_tmp):
            continue
        wav_path = work_dir / "wav" / "hard_neg_nonverbal" / f"vs_{ans}_{i:04d}.wav"
        if decode_to_wav48k(raw_tmp, wav_path, opus_transcode=True, opus_bitrate="24k"):
            vs_counts[ans] = vs_counts.get(ans, 0) + 1
            records.append(
                ClipRecord(
                    clip_id=f"vocalsound:{i:04d}",
                    name=f"vocalsound:{ans}:{i:04d}",
                    wav_path=wav_path,
                    label=0,
                    group="hard_neg_nonverbal",
                    wav_48k=read_wav48k(wav_path),
                    fingerprint=[],
                )
            )
        if sum(vs_counts.values()) >= 72:
            break

    # 4. google/fleurs (id_id) Indonesian speech negatives
    print("Loading google/fleurs (id_id) Indonesian speech negatives...")
    pq_info = json.loads(
        urllib.request.urlopen(
            "https://huggingface.co/api/datasets/google/fleurs/parquet/id_id/validation",
            timeout=20,
        ).read()
    )
    pq_local = work_dir / "raw" / "fleurs_id_val_0.parquet"
    pq_local.parent.mkdir(parents=True, exist_ok=True)
    if not pq_local.exists():
        urllib.request.urlretrieve(pq_info[0], pq_local)
    table = pq.read_table(pq_local)
    idxs = list(range(len(table)))
    rng.shuffle(idxs)
    taken_id = 0
    for idx in idxs:
        if taken_id >= 70:
            break
        audio_col = table["audio"][idx].as_py()
        raw_tmp = work_dir / "raw" / "fleurs_id" / f"{idx:04d}.wav"
        if not save_hf_audio_bytes(audio_col, raw_tmp):
            continue
        wav_path = work_dir / "wav" / "id_speech" / f"fleurs_id_{taken_id:03d}.wav"
        if decode_to_wav48k(raw_tmp, wav_path, opus_transcode=True, opus_bitrate="24k"):
            records.append(
                ClipRecord(
                    clip_id=f"fleurs_id:{taken_id:03d}",
                    name=f"fleurs_id:{idx:04d}",
                    wav_path=wav_path,
                    label=0,
                    group="id_speech",
                    wav_48k=read_wav48k(wav_path),
                    fingerprint=[],
                )
            )
            taken_id += 1

    # 5. ashraq/esc50 environmental / SFX negatives
    print("Streaming ashraq/esc50 environmental negatives...")
    ds_esc = load_dataset("ashraq/esc50", split="train", streaming=True)
    ds_esc = ds_esc.cast_column("audio", Audio(decode=False))
    taken_esc = 0
    for i, row in enumerate(ds_esc):
        if i % 3 != 0:
            continue
        raw_tmp = work_dir / "raw" / "esc50" / f"{i:04d}.bin"
        if not save_hf_audio_bytes(row["audio"], raw_tmp):
            continue
        cat = str(row.get("category", "env"))
        wav_path = work_dir / "wav" / "esc50" / f"esc50_{cat}_{taken_esc:03d}.wav"
        if decode_to_wav48k(raw_tmp, wav_path, opus_transcode=True, opus_bitrate="24k"):
            records.append(
                ClipRecord(
                    clip_id=f"esc50:{i:04d}",
                    name=f"esc50:{cat}:{i:04d}",
                    wav_path=wav_path,
                    label=0,
                    group="esc50",
                    wav_48k=read_wav48k(wav_path),
                    fingerprint=[],
                )
            )
            taken_esc += 1
        if taken_esc >= 60:
            break

    return records


def build_onnx_sessions(export_dir: Path) -> tuple[Any, Any, Path, Path]:
    import onnxruntime as ort

    export_dir.mkdir(parents=True, exist_ok=True)
    ced_path = export_dir / "ced_small.onnx"
    clap_path = export_dir / "clap_audio.onnx"

    if not ced_path.exists():
        export_ced_from_hf(ced_path)
    if not clap_path.exists():
        export_clap_from_hf(clap_path)

    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    ced_sess = ort.InferenceSession(str(ced_path), sess_options=opts, providers=providers)
    clap_sess = ort.InferenceSession(str(clap_path), sess_options=opts, providers=providers)
    print("ONNX providers:", ced_sess.get_providers())
    return ced_sess, clap_sess, ced_path, clap_path


def verify_dsp_parity(records: list[ClipRecord]) -> dict[str, float]:
    """Verify app.audio pure-NumPy feature extractors against HuggingFace preprocessors."""
    from transformers import AutoFeatureExtractor, ClapProcessor

    ced_fe = AutoFeatureExtractor.from_pretrained("mispeech/ced-small", trust_remote_code=True)
    clap_proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")

    max_ced_diff = 0.0
    max_clap_diff = 0.0
    for rec in records[:6]:
        trimmed = trim_and_clamp_48k(rec.wav_48k, max_duration_s=15)
        wav_16k = resample_48k_to_16k(trimmed)

        np_ced = extract_ced_features(wav_16k)
        hf_ced = ced_fe(wav_16k, sampling_rate=16000, return_tensors="pt")["input_values"].numpy()
        max_ced_diff = max(max_ced_diff, float(np.max(np.abs(np_ced - hf_ced))))

        clap_slice = trimmed[:CLAP_MAX_SAMPLES]
        np_clap = extract_clap_features(clap_slice)
        hf_clap = clap_proc(audio=clap_slice, sampling_rate=48000, return_tensors="np")[
            "input_features"
        ]
        max_clap_diff = max(max_clap_diff, float(np.max(np.abs(np_clap - hf_clap))))

    return {"ced_feature_max_diff": max_ced_diff, "clap_feature_max_diff": max_clap_diff}


def make_augmented_seed_pos(
    seed_pos_records: list[ClipRecord],
    work_dir: Path,
    ced_sess: Any,
    clap_sess: Any,
) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Generate codec/gain augmentations per original clip ID (kept strictly in-fold)."""
    aug_filters = [
        ("opus16k", True, "16k", None),
        ("loud_clip", True, "24k", "volume=2.2,alimiter=limit=0.95"),
        ("soft_gain", True, "24k", "volume=0.55"),
    ]
    out: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for rec in seed_pos_records:
        out[rec.clip_id] = []
        for tag, use_opus, br, af in aug_filters:
            aug_wav_path = (
                work_dir / "wav" / "aug_pos" / f"{rec.clip_id.replace(':', '_')}_{tag}.wav"
            )
            if decode_to_wav48k(
                rec.wav_path,
                aug_wav_path,
                opus_transcode=use_opus,
                opus_bitrate=br,
                extra_af=af,
            ):
                w = read_wav48k(aug_wav_path)
                out[rec.clip_id].append(extract_clip_window_embeddings(w, ced_sess, clap_sess))
    return out


def _cascade_decide(
    pc: float,
    pl: float,
    ced_allow: float,
    ced_block: float,
    w_ced: float,
    w_clap: float,
    ens_thresh: float,
) -> tuple[int, int]:
    if pc < ced_allow:
        return 0, 0
    if pc >= ced_block:
        return 1, 0
    score = w_clap * pl + w_ced * pc
    return (1 if score >= ens_thresh else 0), 1


def evaluate_cv(
    seed_records: list[ClipRecord],
    seed_groups: np.ndarray,
    X_ced_seed: Sequence[np.ndarray],
    X_clap_seed: Sequence[np.ndarray],
    extra_train_records: list[ClipRecord],
    X_ced_extra: Sequence[np.ndarray],
    X_clap_extra: Sequence[np.ndarray],
    aug_pos_map: dict[str, list[tuple[np.ndarray, np.ndarray]]] | None,
    C_val: float,
    include_ext_pos: bool,
    ced_allow: float,
    ced_block: float,
    w_ced: float,
    w_clap: float,
    ens_thresh: float,
    n_splits: int = 5,
    subset_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run strict anti-leakage StratifiedGroupKFold CV across seed and external negatives."""
    active_idx = (
        np.arange(len(seed_records), dtype=int) if subset_indices is None else subset_indices
    )
    y_active = np.array([seed_records[i].label for i in active_idx], dtype=int)
    g_active = seed_groups[active_idx]
    effective_splits = max(
        2,
        min(
            n_splits,
            len(set(g_active[y_active == 1])),
            len(set(g_active[y_active == 0])),
        ),
    )
    skf = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=SEED)

    ext_keep = [
        i for i, r in enumerate(extra_train_records) if (r.group != "ext_pos" or include_ext_pos)
    ]
    ext_neg_idx = [i for i in ext_keep if extra_train_records[i].label == 0]
    ext_pos_idx = [i for i in ext_keep if extra_train_records[i].label == 1]

    rng = np.random.default_rng(SEED)
    ext_neg_perm = rng.permutation(ext_neg_idx)
    ext_neg_folds = np.array_split(ext_neg_perm, effective_splits)

    oof_ced_seed = np.zeros(len(active_idx), dtype=np.float64)
    oof_clap_seed = np.zeros(len(active_idx), dtype=np.float64)
    oof_ced_ext_neg: dict[int, float] = {}
    oof_clap_ext_neg: dict[int, float] = {}
    fold_f1s: list[float] = []

    for fold_i, (tr_rel, val_rel) in enumerate(skf.split(active_idx, y_active, groups=g_active)):
        tr_seed = active_idx[tr_rel]
        val_seed = active_idx[val_rel]
        tr_ext_neg = np.concatenate(
            [ext_neg_folds[j] for j in range(effective_splits) if j != fold_i]
        )
        val_ext_neg = ext_neg_folds[fold_i]

        X_tr_ced = [X_ced_seed[i] for i in tr_seed]
        X_tr_clap = [X_clap_seed[i] for i in tr_seed]
        y_tr = [seed_records[i].label for i in tr_seed]

        if aug_pos_map:
            for idx in tr_seed:
                rec = seed_records[idx]
                if rec.label == 1 and rec.clip_id in aug_pos_map:
                    for ec, el in aug_pos_map[rec.clip_id]:
                        X_tr_ced.append(ec)
                        X_tr_clap.append(el)
                        y_tr.append(1)

        for idx in ext_pos_idx:
            X_tr_ced.append(X_ced_extra[idx])
            X_tr_clap.append(X_clap_extra[idx])
            y_tr.append(1)

        for idx in tr_ext_neg:
            X_tr_ced.append(X_ced_extra[int(idx)])
            X_tr_clap.append(X_clap_extra[int(idx)])
            y_tr.append(0)

        sc_c, clf_c = fit_window_probe(X_tr_ced, y_tr, c_val=C_val)
        sc_l, clf_l = fit_window_probe(X_tr_clap, y_tr, c_val=C_val)

        p_c_val = predict_clip_max_proba(sc_c, clf_c, [X_ced_seed[i] for i in val_seed])
        p_l_val = predict_clip_max_proba(sc_l, clf_l, [X_clap_seed[i] for i in val_seed])
        oof_ced_seed[val_rel] = p_c_val
        oof_clap_seed[val_rel] = p_l_val

        fold_preds = [
            _cascade_decide(float(pc), float(pl), ced_allow, ced_block, w_ced, w_clap, ens_thresh)[
                0
            ]
            for pc, pl in zip(p_c_val, p_l_val, strict=True)
        ]
        fold_f1s.append(float(f1_score(y_active[val_rel], fold_preds, zero_division=0)))

        if len(val_ext_neg) > 0:
            p_c_ex = predict_clip_max_proba(sc_c, clf_c, [X_ced_extra[int(i)] for i in val_ext_neg])
            p_l_ex = predict_clip_max_proba(
                sc_l, clf_l, [X_clap_extra[int(i)] for i in val_ext_neg]
            )
            for k, pc, pl in zip(val_ext_neg, p_c_ex, p_l_ex, strict=True):
                oof_ced_ext_neg[int(k)] = float(pc)
                oof_clap_ext_neg[int(k)] = float(pl)

    cas_preds, clap_calls = [], 0
    for pc, pl in zip(oof_ced_seed, oof_clap_seed, strict=True):
        pred, used_clap = _cascade_decide(
            float(pc), float(pl), ced_allow, ced_block, w_ced, w_clap, ens_thresh
        )
        cas_preds.append(pred)
        clap_calls += used_clap
    cas_preds_arr = np.array(cas_preds, dtype=int)
    p_ens_seed = w_clap * oof_clap_seed + w_ced * oof_ced_seed

    _, fp, fn, _ = confusion_matrix(y_active, cas_preds_arr, labels=[0, 1]).ravel()
    ced_preds_arr = (oof_ced_seed >= 0.5).astype(int)
    _, ced_fp, ced_fn, _ = confusion_matrix(y_active, ced_preds_arr, labels=[0, 1]).ravel()
    clap_preds_arr = (oof_clap_seed >= 0.5).astype(int)
    _, clap_fp, clap_fn, _ = confusion_matrix(y_active, clap_preds_arr, labels=[0, 1]).ravel()

    ext_fpr: dict[str, dict[str, Any]] = {}
    for grp in ("id_speech", "hard_neg_nonverbal", "esc50"):
        idxs = [i for i in ext_neg_idx if extra_train_records[i].group == grp]
        if not idxs:
            continue
        ced_f = sum(1 for i in idxs if oof_ced_ext_neg[i] >= 0.5)
        clap_f = sum(1 for i in idxs if oof_clap_ext_neg[i] >= 0.5)
        cas_f = sum(
            1
            for i in idxs
            if _cascade_decide(
                oof_ced_ext_neg[i],
                oof_clap_ext_neg[i],
                ced_allow,
                ced_block,
                w_ced,
                w_clap,
                ens_thresh,
            )[0]
            == 1
        )
        ext_fpr[grp] = {
            "total": len(idxs),
            "ced_fp": ced_f,
            "ced_fpr": round(ced_f / len(idxs), 4),
            "clap_fp": clap_f,
            "clap_fpr": round(clap_f / len(idxs), 4),
            "cascade_fp": cas_f,
            "cascade_fpr": round(cas_f / len(idxs), 4),
        }

    return {
        "in_domain_ced_auc": round(float(roc_auc_score(y_active, oof_ced_seed)), 4),
        "in_domain_ced_f1": round(float(f1_score(y_active, ced_preds_arr, zero_division=0)), 4),
        "in_domain_ced_fp": int(ced_fp),
        "in_domain_ced_fn": int(ced_fn),
        "in_domain_clap_auc": round(float(roc_auc_score(y_active, oof_clap_seed)), 4),
        "in_domain_clap_f1": round(float(f1_score(y_active, clap_preds_arr, zero_division=0)), 4),
        "in_domain_clap_fp": int(clap_fp),
        "in_domain_clap_fn": int(clap_fn),
        "in_domain_ens_auc": round(float(roc_auc_score(y_active, p_ens_seed)), 4),
        "in_domain_ens_pr_auc": round(float(average_precision_score(y_active, p_ens_seed)), 4),
        "in_domain_cascade_f1": round(float(f1_score(y_active, cas_preds_arr, zero_division=0)), 4),
        "in_domain_fold_f1_mean": round(float(np.mean(fold_f1s)), 4),
        "in_domain_fold_f1_std": round(float(np.std(fold_f1s)), 4),
        "in_domain_cascade_precision": round(
            float(precision_score(y_active, cas_preds_arr, zero_division=0)), 4
        ),
        "in_domain_cascade_recall": round(
            float(recall_score(y_active, cas_preds_arr, zero_division=0)), 4
        ),
        "in_domain_cascade_fp": int(fp),
        "in_domain_cascade_fn": int(fn),
        "clap_trigger_rate": round(clap_calls / len(active_idx), 4),
        "ced_calibration": calibration_metrics(y_active, oof_ced_seed),
        "clap_calibration": calibration_metrics(y_active, oof_clap_seed),
        "external_fpr": ext_fpr,
        "_oof_ced": oof_ced_seed,
        "_oof_clap": oof_clap_seed,
    }


def _rank_key(item: dict[str, Any]) -> tuple[float, float, float, float, float]:
    m = item["metrics"]
    id_fpr = m["external_fpr"].get("id_speech", {}).get("cascade_fpr", 0.0)
    nv_fpr = m["external_fpr"].get("hard_neg_nonverbal", {}).get("cascade_fpr", 0.0)
    esc_fpr = m["external_fpr"].get("esc50", {}).get("cascade_fpr", 0.0)
    return (
        -round(id_fpr + nv_fpr + esc_fpr, 4),
        m["in_domain_cascade_f1"],
        m["in_domain_ens_pr_auc"],
        m["in_domain_ens_auc"],
        -float(m["in_domain_cascade_fp"]),
    )


def run_nested_cv(
    seed_records: list[ClipRecord],
    seed_groups: np.ndarray,
    X_ced_seed: Sequence[np.ndarray],
    X_clap_seed: Sequence[np.ndarray],
    extra_records: list[ClipRecord],
    X_ced_ext: Sequence[np.ndarray],
    X_clap_ext: Sequence[np.ndarray],
    aug_pos_map: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    candidate_configs: Sequence[tuple[str, bool, bool, float, float, float, float]],
) -> dict[str, Any]:
    """Run outer-loop Nested CV so hyperparameter selection bias is measured honestly."""
    y_seed = np.array([r.label for r in seed_records], dtype=int)
    n_outer = max(
        2,
        min(
            5,
            len(set(seed_groups[y_seed == 1])),
            len(set(seed_groups[y_seed == 0])),
        ),
    )
    outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=SEED)
    ext_neg_idx = [i for i, r in enumerate(extra_records) if r.label == 0]

    outer_f1s: list[float] = []
    outer_aucs: list[float] = []
    for tr_idx, val_idx in outer_cv.split(seed_records, y_seed, groups=seed_groups):
        best_cfg = None
        best_inner_score: tuple[float, ...] | None = None
        for cfg in candidate_configs:
            _, inc_ext_pos, use_aug, c_val, ced_a, ced_b, ens_t = cfg
            m_in = evaluate_cv(
                seed_records=seed_records,
                seed_groups=seed_groups,
                X_ced_seed=X_ced_seed,
                X_clap_seed=X_clap_seed,
                extra_train_records=extra_records,
                X_ced_extra=X_ced_ext,
                X_clap_extra=X_clap_ext,
                aug_pos_map=aug_pos_map if use_aug else None,
                C_val=c_val,
                include_ext_pos=inc_ext_pos,
                ced_allow=ced_a,
                ced_block=ced_b,
                w_ced=0.5,
                w_clap=0.5,
                ens_thresh=ens_t,
                n_splits=3,
                subset_indices=tr_idx,
            )
            sc_tuple = _rank_key({"metrics": m_in})
            if best_inner_score is None or sc_tuple > best_inner_score:
                best_inner_score = sc_tuple
                best_cfg = cfg

        assert best_cfg is not None
        _, inc_ext_pos, use_aug, c_val, ced_a, ced_b, ens_t = best_cfg

        X_tr_ced = [X_ced_seed[i] for i in tr_idx]
        X_tr_clap = [X_clap_seed[i] for i in tr_idx]
        y_tr = [seed_records[i].label for i in tr_idx]
        if use_aug:
            for idx in tr_idx:
                rec = seed_records[idx]
                if rec.label == 1 and rec.clip_id in aug_pos_map:
                    for ec, el in aug_pos_map[rec.clip_id]:
                        X_tr_ced.append(ec)
                        X_tr_clap.append(el)
                        y_tr.append(1)
        for idx, rec in enumerate(extra_records):
            if rec.group == "ext_pos" and not inc_ext_pos:
                continue
            if idx in ext_neg_idx or rec.label == 1:
                X_tr_ced.append(X_ced_ext[idx])
                X_tr_clap.append(X_clap_ext[idx])
                y_tr.append(rec.label)

        sc_c, clf_c = fit_window_probe(X_tr_ced, y_tr, c_val=c_val)
        sc_l, clf_l = fit_window_probe(X_tr_clap, y_tr, c_val=c_val)
        p_c = predict_clip_max_proba(sc_c, clf_c, [X_ced_seed[i] for i in val_idx])
        p_l = predict_clip_max_proba(sc_l, clf_l, [X_clap_seed[i] for i in val_idx])
        preds = [
            _cascade_decide(float(pc), float(pl), ced_a, ced_b, 0.5, 0.5, ens_t)[0]
            for pc, pl in zip(p_c, p_l, strict=True)
        ]
        outer_f1s.append(float(f1_score(y_seed[val_idx], preds, zero_division=0)))
        outer_aucs.append(float(roc_auc_score(y_seed[val_idx], 0.5 * p_c + 0.5 * p_l)))

    return {
        "n_outer_folds": n_outer,
        "outer_f1_mean": round(float(np.mean(outer_f1s)), 4),
        "outer_f1_std": round(float(np.std(outer_f1s)), 4),
        "outer_auc_mean": round(float(np.mean(outer_aucs)), 4),
        "outer_auc_std": round(float(np.std(outer_aucs)), 4),
    }


def build_fingerprints(seed_pos_records: list[ClipRecord]) -> dict[str, Any]:
    """Extract Chromaprint fingerprints for positive seed clips meeting MIN_FP_OVERLAP."""
    items = []
    skipped = []
    for rec in seed_pos_records:
        fp = rec.fingerprint
        dur = rec.fp_duration
        if not fp:
            dur, fp = extract_fpcalc(rec.wav_path, length_seconds=15)
        if len(fp) >= MIN_FP_OVERLAP:
            items.append(
                {
                    "name": rec.name,
                    "duration": round(float(dur), 2),
                    "fingerprint": fp,
                }
            )
        else:
            skipped.append(rec.name)
    print(f"Fingerprints built: {len(items)} saved, {len(skipped)} skipped")
    return {"version": 1, "items": items}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate audio-nsfw-detector probes with public + seed data."
    )
    parser.add_argument(
        "--seed-dir",
        type=Path,
        required=True,
        help="Directory with positif/ and negatif/ audio folders",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "audio_mod_work",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "export")
    parser.add_argument(
        "--skip-parity",
        action="store_true",
        help="Skip HuggingFace preprocessor parity check",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Fit out-of-fold Platt scaling to calibrate class_weight='balanced' probabilities",
    )
    args = parser.parse_args()

    rng = random.Random(SEED)  # noqa: S311 - reproducible ML dataset shuffling
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Loading Seed Dataset ===")
    seed_records = load_seed_dataset(args.seed_dir, args.work_dir)
    seed_groups = assign_acoustic_groups([r.fingerprint for r in seed_records])
    print(
        f"Seed clips: {sum(r.label == 1 for r in seed_records)} pos, "
        f"{sum(r.label == 0 for r in seed_records)} neg, "
        f"{len(set(seed_groups))} acoustic groups"
    )

    print("\n=== 2. Loading Public Datasets ===")
    extra_records = load_public_datasets(args.work_dir, rng)
    group_counts: dict[str, int] = {}
    for r in extra_records:
        group_counts[r.group] = group_counts.get(r.group, 0) + 1
    print("External curated counts:", group_counts)

    parity: dict[str, float] = {}
    if not args.skip_parity:
        print("\n=== 3. Verifying DSP Parity vs HuggingFace ===")
        parity = verify_dsp_parity(seed_records)
        print("DSP parity:", parity)

    print("\n=== 4. Extracting Window Embeddings via ONNX ===")
    ced_sess, clap_sess, ced_path, clap_path = build_onnx_sessions(args.out_dir)

    def _extract_windows(recs: Sequence[ClipRecord]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        c_list, l_list = [], []
        for r in recs:
            ec, el = extract_clip_window_embeddings(r.wav_48k, ced_sess, clap_sess)
            c_list.append(ec)
            l_list.append(el)
        return c_list, l_list

    X_ced_seed, X_clap_seed = _extract_windows(seed_records)
    X_ced_ext, X_clap_ext = _extract_windows(extra_records)
    seed_pos = [r for r in seed_records if r.label == 1]
    aug_pos_map = make_augmented_seed_pos(seed_pos, args.work_dir, ced_sess, clap_sess)

    print("\n=== 5. Running Ablation & Hyperparameter Sweep ===")
    candidate_configs: list[tuple[str, bool, bool, float, float, float, float]] = []
    for name, include_ext_pos, use_aug in [
        ("rich_neg_only_no_aug", False, False),
        ("rich_neg_with_infold_aug", False, True),
        ("rich_neg_plus_ext_moan_with_aug", True, True),
    ]:
        for c_val in (0.05, 0.1, 0.25, 0.5):
            for ced_allow, ced_block, ens_t in [
                (0.25, 0.85, 0.50),
                (0.20, 0.80, 0.50),
                (0.30, 0.85, 0.55),
            ]:
                candidate_configs.append(
                    (name, include_ext_pos, use_aug, c_val, ced_allow, ced_block, ens_t)
                )

    experiments: list[dict[str, Any]] = []
    for name, include_ext_pos, use_aug, c_val, ced_allow, ced_block, ens_t in candidate_configs:
        m = evaluate_cv(
            seed_records=seed_records,
            seed_groups=seed_groups,
            X_ced_seed=X_ced_seed,
            X_clap_seed=X_clap_seed,
            extra_train_records=extra_records,
            X_ced_extra=X_ced_ext,
            X_clap_extra=X_clap_ext,
            aug_pos_map=aug_pos_map if use_aug else None,
            C_val=c_val,
            include_ext_pos=include_ext_pos,
            ced_allow=ced_allow,
            ced_block=ced_block,
            w_ced=0.5,
            w_clap=0.5,
            ens_thresh=ens_t,
        )
        experiments.append(
            {
                "experiment": name,
                "C": c_val,
                "include_ext_pos": include_ext_pos,
                "use_aug": use_aug,
                "ced_allow": ced_allow,
                "ced_block": ced_block,
                "ensemble_thresh": ens_t,
                "metrics": m,
            }
        )

    experiments.sort(key=_rank_key, reverse=True)
    best = experiments[0]
    nested_summary = run_nested_cv(
        seed_records=seed_records,
        seed_groups=seed_groups,
        X_ced_seed=X_ced_seed,
        X_clap_seed=X_clap_seed,
        extra_records=extra_records,
        X_ced_ext=X_ced_ext,
        X_clap_ext=X_clap_ext,
        aug_pos_map=aug_pos_map,
        candidate_configs=candidate_configs,
    )
    print("Nested CV unbiased summary:", json.dumps(nested_summary, indent=2))

    y_seed = np.array([r.label for r in seed_records], dtype=int)
    oof_ced_best = best["metrics"].pop("_oof_ced")
    oof_clap_best = best["metrics"].pop("_oof_clap")
    for exp in experiments[1:]:
        exp["metrics"].pop("_oof_ced", None)
        exp["metrics"].pop("_oof_clap", None)

    ced_cal_a, ced_cal_b = (
        fit_platt_calibrator(oof_ced_best, y_seed) if args.calibrate else (1.0, 0.0)
    )
    clap_cal_a, clap_cal_b = (
        fit_platt_calibrator(oof_clap_best, y_seed) if args.calibrate else (1.0, 0.0)
    )

    X_fin_ced = list(X_ced_seed)
    X_fin_clap = list(X_clap_seed)
    y_fin = [r.label for r in seed_records]

    if best["use_aug"]:
        for r in seed_pos:
            for ec, el in aug_pos_map.get(r.clip_id, []):
                X_fin_ced.append(ec)
                X_fin_clap.append(el)
                y_fin.append(1)

    for i, r in enumerate(extra_records):
        if r.group != "ext_pos" or best["include_ext_pos"]:
            X_fin_ced.append(X_ced_ext[i])
            X_fin_clap.append(X_clap_ext[i])
            y_fin.append(r.label)

    sc_ced_full, clf_ced_full = fit_window_probe(X_fin_ced, y_fin, c_val=best["C"])
    sc_clap_full, clf_clap_full = fit_window_probe(X_fin_clap, y_fin, c_val=best["C"])

    bm = best["metrics"]
    classifier_artifact = {
        "version": 3,
        "exported_at": datetime.now(UTC).isoformat(),
        "training_config": {
            "experiment": best["experiment"],
            "C": best["C"],
            "include_ext_pos": best["include_ext_pos"],
            "use_aug": best["use_aug"],
            "cv_splitter": "StratifiedGroupKFold",
            "window_pooling": "max_prob",
            "calibrated": bool(args.calibrate),
        },
        "onnx_sha256": {
            "ced_small": file_sha256(ced_path),
            "clap_audio": file_sha256(clap_path),
        },
        "dataset": {
            "in_domain_pos": int(sum(r.label == 1 for r in seed_records)),
            "in_domain_neg": int(sum(r.label == 0 for r in seed_records)),
            "aug_pos": int(sum(len(v) for v in aug_pos_map.values())) if best["use_aug"] else 0,
            "id_speech_neg": group_counts.get("id_speech", 0),
            "hard_neg_nonverbal": group_counts.get("hard_neg_nonverbal", 0),
            "esc50_neg": group_counts.get("esc50", 0),
            "ext_pos": group_counts.get("ext_pos", 0) if best["include_ext_pos"] else 0,
        },
        "cv_metrics": {
            "ensemble_auc": bm["in_domain_ens_auc"],
            "ensemble_pr_auc": bm["in_domain_ens_pr_auc"],
            "cascade_f1": bm["in_domain_cascade_f1"],
            "fold_f1_mean": bm["in_domain_fold_f1_mean"],
            "fold_f1_std": bm["in_domain_fold_f1_std"],
            "nested_cv": nested_summary,
            "in_domain_fp": bm["in_domain_cascade_fp"],
            "in_domain_fn": bm["in_domain_cascade_fn"],
            "ced_only_auc": bm["in_domain_ced_auc"],
            "ced_only_f1": bm["in_domain_ced_f1"],
            "clap_trigger_rate": bm["clap_trigger_rate"],
            "external_fpr": bm["external_fpr"],
        },
        "cascade": {
            "ced_allow_thresh": best["ced_allow"],
            "ced_block_thresh": best["ced_block"],
            "w_clap": 0.5,
            "w_ced": 0.5,
            "ensemble_block_thresh": best["ensemble_thresh"],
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

    (args.out_dir / "classifier.json").write_text(json.dumps(classifier_artifact), encoding="utf-8")
    (args.out_dir / "fingerprints.json").write_text(
        json.dumps(build_fingerprints(seed_pos)), encoding="utf-8"
    )
    (args.out_dir / "eval_report.json").write_text(
        json.dumps(
            {
                "parity": parity,
                "dataset_counts": group_counts,
                "nested_cv": nested_summary,
                "best": best,
                "top_5_experiments": experiments[:5],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"All artifacts written to {args.out_dir}")


if __name__ == "__main__":
    main()
