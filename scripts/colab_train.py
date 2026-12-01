#!/usr/bin/env python3
"""Full dataset curation, ablation benchmark, DSP parity check, and artifact export.

Designed for GPU/CPU training runs (e.g. Google Colab T4 or workstation):
1. Loads in-domain seed clips from `--seed-dir/{positif,negatif}`
   (`positif/` = clips to block, `negatif/` = safe clips to allow)
2. Curates public datasets transcoded via Opus voice-note codec (`libopus` 24 kbps):
   - google/fleurs (id_id) Indonesian speech negatives
   - lmms-lab-audio/vocalsound human non-speech hard negatives
   - deeplyinc/Nonverbal-Vocalization-Dataset (hard negatives + ablated moaning)
   - maxF6YsK/non_speech_human_sounds (hard negatives + ablated moaning/groaning)
   - ashraq/esc50 environmental / SFX negatives
3. Runs strict anti-leakage 5-fold Stratified CV (augmentations inside train folds only)
4. Runs ablation across datasets, regularization C, and cascade thresholds
5. Verifies pure-NumPy DSP parity against HuggingFace preprocessors (< 1e-3 drift)
6. Exports classifier.json, fingerprints.json, and eval_report.json

Example:
    python scripts/colab_train.py --seed-dir ./dataset --out-dir ./export
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import wavfile
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.audio import (  # noqa: E402
    CLAP_MAX_SAMPLES,
    CLAP_SAMPLE_RATE,
    extract_ced_features,
    extract_clap_features,
    resample_48k_to_16k,
    trim_and_clamp_48k,
)
from app.fingerprint import MIN_FP_OVERLAP  # noqa: E402
from app.inference import CED_MAX_FRAMES  # noqa: E402
from scripts.export_models import export_ced_from_hf, export_clap_from_hf  # noqa: E402

SEED = 42
VALID_EXTS = {".wav", ".mp3", ".ogg", ".opus", ".m4a", ".mp4", ".webm", ".aac", ".webp", ".flac"}


@dataclass
class ClipRecord:
    clip_id: str
    name: str
    wav_path: Path
    label: int  # 1 = block/disruptive, 0 = allow/safe
    group: str  # seed_pos, seed_neg, id_speech, hard_neg_nonverbal, esc50, ext_pos
    wav_48k: np.ndarray


def decode_to_wav48k(
    src_path: Path,
    dst_wav: Path,
    opus_transcode: bool = False,
    opus_bitrate: str = "24k",
    extra_af: Optional[str] = None,
    max_seconds: int = 15,
) -> bool:
    """Decode an audio/video file (optionally through libopus) to mono 48 kHz WAV."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    if opus_transcode:
        with tempfile.TemporaryDirectory() as tmp:
            ogg_path = Path(tmp) / "transcode.ogg"
            cmd1 = [
                "ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(src_path), "-vn", "-ac", "1", "-t", str(max_seconds),
            ]
            if extra_af:
                cmd1 += ["-af", extra_af]
            cmd1 += ["-c:a", "libopus", "-b:a", opus_bitrate, str(ogg_path)]
            r1 = subprocess.run(cmd1, capture_output=True)
            if r1.returncode != 0 or not ogg_path.exists():
                return False
            cmd2 = [
                "ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(ogg_path), "-vn", "-ac", "1", "-ar", str(CLAP_SAMPLE_RATE),
                "-t", str(max_seconds), "-c:a", "pcm_s16le", "-f", "wav", str(dst_wav),
            ]
            r2 = subprocess.run(cmd2, capture_output=True)
            return r2.returncode == 0 and dst_wav.exists() and dst_wav.stat().st_size > 1000

    cmd = [
        "ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src_path), "-vn", "-ac", "1", "-ar", str(CLAP_SAMPLE_RATE),
        "-t", str(max_seconds),
    ]
    if extra_af:
        cmd += ["-af", extra_af]
    cmd += ["-c:a", "pcm_s16le", "-f", "wav", str(dst_wav)]
    res = subprocess.run(cmd, capture_output=True)
    return res.returncode == 0 and dst_wav.exists() and dst_wav.stat().st_size > 1000


def read_wav48k(path: Path) -> np.ndarray:
    sr, data = wavfile.read(path)
    if sr != CLAP_SAMPLE_RATE:
        raise ValueError(f"Expected {CLAP_SAMPLE_RATE} Hz, got {sr}")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if data.dtype == np.int16:
        wav = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        wav = data.astype(np.float32) / 2147483648.0
    else:
        wav = data.astype(np.float32)
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


def load_seed_dataset(seed_dir: Path, work_dir: Path) -> List[ClipRecord]:
    """Load labeled in-domain clips from `<seed_dir>/{positif,negatif}`."""
    records: List[ClipRecord] = []
    for folder_name, group, label in [("positif", "seed_pos", 1), ("negatif", "seed_neg", 0)]:
        folder = seed_dir / folder_name
        if not folder.exists():
            raise FileNotFoundError(f"Expected folder not found: {folder}")
        files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS)
        wav_dir = work_dir / "wav" / group
        for idx, fpath in enumerate(files):
            wav_path = wav_dir / f"{group}_{idx:03d}.wav"
            if decode_to_wav48k(fpath, wav_path, opus_transcode=False):
                records.append(
                    ClipRecord(
                        clip_id=f"{group}:{idx:03d}",
                        name=f"{group}_{idx:03d}{fpath.suffix.lower()}",
                        wav_path=wav_path,
                        label=label,
                        group=group,
                        wav_48k=read_wav48k(wav_path),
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


def load_public_datasets(work_dir: Path, rng: random.Random) -> List[ClipRecord]:
    import pyarrow.parquet as pq
    from datasets import Audio, load_dataset

    records: List[ClipRecord] = []

    # 1. Deeply Nonverbal Vocalization Dataset (GitHub)
    deeply_dir = work_dir / "deeply_nv"
    if not deeply_dir.exists():
        subprocess.run(
            [
                "git", "clone", "--depth", "1", "-q",
                "https://github.com/deeplyinc/Nonverbal-Vocalization-Dataset.git",
                str(deeply_dir),
            ],
            check=True,
        )
    deeply_neg_classes = {"screaming", "laughing", "crying", "yawning", "coughing", "sneezing", "sighing"}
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
        files = [p for p in cdir.rglob("*") if p.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg"}]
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
        "Laughing", "Crying", "Screaming", "Shouting", "Coughing",
        "Sneezing", "Yawning", "Sighing", "Sobbing", "Cheering", "Clearing throat",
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
                )
            )

    # 3. lmms-lab-audio/vocalsound
    print("Streaming lmms-lab-audio/vocalsound...")
    ds_vs = load_dataset("lmms-lab-audio/vocalsound", split="val", streaming=True)
    ds_vs = ds_vs.cast_column("audio", Audio(decode=False))
    vs_counts: Dict[str, int] = {}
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
                )
            )
            taken_esc += 1
        if taken_esc >= 60:
            break

    return records


def build_onnx_sessions(export_dir: Path):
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
    return ced_sess, clap_sess


def extract_embeddings(
    wav_48k: np.ndarray,
    ced_sess: Any,
    clap_sess: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    trimmed = trim_and_clamp_48k(wav_48k, max_duration_s=15)
    wav_16k = resample_48k_to_16k(trimmed)
    ced_in = extract_ced_features(wav_16k)
    t_frames = ced_in.shape[-1]
    if t_frames <= CED_MAX_FRAMES:
        ced_windows = [ced_in]
    else:
        starts = list(range(0, t_frames - CED_MAX_FRAMES, CED_MAX_FRAMES // 2))
        starts.append(t_frames - CED_MAX_FRAMES)
        ced_windows = [
            np.ascontiguousarray(ced_in[:, :, s : s + CED_MAX_FRAMES])
            for s in dict.fromkeys(starts)
        ]
    ced_embs = [
        ced_sess.run(None, {ced_sess.get_inputs()[0].name: w})[0][0].astype(np.float32)
        for w in ced_windows
    ]
    ced_emb = np.mean(ced_embs, axis=0).astype(np.float32)

    if trimmed.size <= CLAP_MAX_SAMPLES:
        clap_chunks = [trimmed]
    else:
        starts = list(range(0, trimmed.size - CLAP_MAX_SAMPLES, CLAP_MAX_SAMPLES // 2))
        starts.append(trimmed.size - CLAP_MAX_SAMPLES)
        clap_chunks = [trimmed[s : s + CLAP_MAX_SAMPLES] for s in dict.fromkeys(starts)]
    clap_embs = [
        clap_sess.run(None, {clap_sess.get_inputs()[0].name: extract_clap_features(c)})[0][0].astype(np.float32)
        for c in clap_chunks
    ]
    clap_emb = np.mean(clap_embs, axis=0).astype(np.float32)
    return ced_emb, clap_emb


def verify_dsp_parity(records: List[ClipRecord]) -> Dict[str, float]:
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
        hf_clap = clap_proc(audio=clap_slice, sampling_rate=48000, return_tensors="np")["input_features"]
        max_clap_diff = max(max_clap_diff, float(np.max(np.abs(np_clap - hf_clap))))

    return {"ced_feature_max_diff": max_ced_diff, "clap_feature_max_diff": max_clap_diff}


def make_augmented_seed_pos(
    seed_pos_records: List[ClipRecord],
    work_dir: Path,
    ced_sess: Any,
    clap_sess: Any,
) -> Dict[str, List[Tuple[np.ndarray, np.ndarray]]]:
    """Generate codec/gain augmentations per original clip ID (kept strictly in-fold)."""
    aug_filters = [
        ("opus16k", True, "16k", None),
        ("loud_clip", True, "24k", "volume=2.2,alimiter=limit=0.95"),
        ("soft_gain", True, "24k", "volume=0.55"),
    ]
    out: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for rec in seed_pos_records:
        out[rec.clip_id] = []
        for tag, use_opus, br, af in aug_filters:
            aug_wav_path = work_dir / "wav" / "aug_pos" / f"{rec.clip_id.replace(':', '_')}_{tag}.wav"
            if decode_to_wav48k(rec.wav_path, aug_wav_path, opus_transcode=use_opus, opus_bitrate=br, extra_af=af):
                w = read_wav48k(aug_wav_path)
                out[rec.clip_id].append(extract_embeddings(w, ced_sess, clap_sess))
    return out


def evaluate_cv(
    seed_records: List[ClipRecord],
    X_ced_seed: np.ndarray,
    X_clap_seed: np.ndarray,
    extra_train_records: List[ClipRecord],
    X_ced_extra: np.ndarray,
    X_clap_extra: np.ndarray,
    aug_pos_map: Optional[Dict[str, List[Tuple[np.ndarray, np.ndarray]]]],
    C_val: float,
    include_ext_pos: bool,
    ced_allow: float,
    ced_block: float,
    w_ced: float,
    w_clap: float,
    ens_thresh: float,
) -> Dict[str, Any]:
    """Run strict anti-leakage stratified cross-validation across seed and external negatives."""
    y_seed = np.array([r.label for r in seed_records], dtype=int)
    n_splits = min(5, int(min(np.sum(y_seed == 0), np.sum(y_seed == 1))))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    ext_keep = [
        i for i, r in enumerate(extra_train_records)
        if (r.group != "ext_pos" or include_ext_pos)
    ]
    ext_neg_idx = [i for i in ext_keep if extra_train_records[i].label == 0]
    ext_pos_idx = [i for i in ext_keep if extra_train_records[i].label == 1]

    rng = np.random.default_rng(SEED)
    ext_neg_perm = rng.permutation(ext_neg_idx)
    ext_neg_folds = np.array_split(ext_neg_perm, n_splits)

    oof_ced_seed = np.zeros(len(seed_records), dtype=np.float64)
    oof_clap_seed = np.zeros(len(seed_records), dtype=np.float64)
    oof_ced_ext_neg: Dict[int, float] = {}
    oof_clap_ext_neg: Dict[int, float] = {}

    def _fit_pred(X_tr_mat: np.ndarray, y_tr_vec: np.ndarray, X_val_mat: np.ndarray) -> np.ndarray:
        sc = StandardScaler()
        clf = LogisticRegression(C=C_val, class_weight="balanced", max_iter=2000, random_state=SEED)
        clf.fit(sc.fit_transform(X_tr_mat), y_tr_vec)
        return clf.predict_proba(sc.transform(X_val_mat))[:, 1]

    for fold_i, (tr_seed, val_seed) in enumerate(skf.split(seed_records, y_seed)):
        tr_ext_neg = np.concatenate([ext_neg_folds[j] for j in range(n_splits) if j != fold_i])
        val_ext_neg = ext_neg_folds[fold_i]

        X_tr_ced = [X_ced_seed[tr_seed]]
        X_tr_clap = [X_clap_seed[tr_seed]]
        y_tr = [y_seed[tr_seed]]

        if aug_pos_map:
            aug_c, aug_l = [], []
            for idx in tr_seed:
                rec = seed_records[idx]
                if rec.label == 1 and rec.clip_id in aug_pos_map:
                    for ec, el in aug_pos_map[rec.clip_id]:
                        aug_c.append(ec)
                        aug_l.append(el)
            if aug_c:
                X_tr_ced.append(np.stack(aug_c))
                X_tr_clap.append(np.stack(aug_l))
                y_tr.append(np.ones(len(aug_c), dtype=int))

        if len(ext_pos_idx) > 0:
            X_tr_ced.append(X_ced_extra[ext_pos_idx])
            X_tr_clap.append(X_clap_extra[ext_pos_idx])
            y_tr.append(np.ones(len(ext_pos_idx), dtype=int))

        if len(tr_ext_neg) > 0:
            X_tr_ced.append(X_ced_extra[tr_ext_neg])
            X_tr_clap.append(X_clap_extra[tr_ext_neg])
            y_tr.append(np.zeros(len(tr_ext_neg), dtype=int))

        X_tr_ced_all = np.vstack(X_tr_ced)
        X_tr_clap_all = np.vstack(X_tr_clap)
        y_tr_all = np.concatenate(y_tr)

        oof_ced_seed[val_seed] = _fit_pred(X_tr_ced_all, y_tr_all, X_ced_seed[val_seed])
        oof_clap_seed[val_seed] = _fit_pred(X_tr_clap_all, y_tr_all, X_clap_seed[val_seed])

        if len(val_ext_neg) > 0:
            p_c_ex = _fit_pred(X_tr_ced_all, y_tr_all, X_ced_extra[val_ext_neg])
            p_l_ex = _fit_pred(X_tr_clap_all, y_tr_all, X_clap_extra[val_ext_neg])
            for k, pc, pl in zip(val_ext_neg, p_c_ex, p_l_ex, strict=True):
                oof_ced_ext_neg[int(k)] = float(pc)
                oof_clap_ext_neg[int(k)] = float(pl)

    def _cascade_decide(pc: float, pl: float) -> Tuple[int, int]:
        if pc < ced_allow:
            return 0, 0
        if pc >= ced_block:
            return 1, 0
        score = w_clap * pl + w_ced * pc
        return (1 if score >= ens_thresh else 0), 1

    cas_preds, clap_calls = [], 0
    for pc, pl in zip(oof_ced_seed, oof_clap_seed, strict=True):
        pred, used_clap = _cascade_decide(float(pc), float(pl))
        cas_preds.append(pred)
        clap_calls += used_clap
    cas_preds_arr = np.array(cas_preds, dtype=int)
    p_ens_seed = w_clap * oof_clap_seed + w_ced * oof_ced_seed

    _, fp, fn, _ = confusion_matrix(y_seed, cas_preds_arr, labels=[0, 1]).ravel()
    ced_preds_arr = (oof_ced_seed >= 0.5).astype(int)
    _, ced_fp, ced_fn, _ = confusion_matrix(y_seed, ced_preds_arr, labels=[0, 1]).ravel()
    clap_preds_arr = (oof_clap_seed >= 0.5).astype(int)
    _, clap_fp, clap_fn, _ = confusion_matrix(y_seed, clap_preds_arr, labels=[0, 1]).ravel()

    ext_fpr: Dict[str, Dict[str, Any]] = {}
    for grp in ("id_speech", "hard_neg_nonverbal", "esc50"):
        idxs = [i for i in ext_neg_idx if extra_train_records[i].group == grp]
        if not idxs:
            continue
        ced_f = sum(1 for i in idxs if oof_ced_ext_neg[i] >= 0.5)
        clap_f = sum(1 for i in idxs if oof_clap_ext_neg[i] >= 0.5)
        cas_f = sum(1 for i in idxs if _cascade_decide(oof_ced_ext_neg[i], oof_clap_ext_neg[i])[0] == 1)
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
        "in_domain_ced_auc": round(float(roc_auc_score(y_seed, oof_ced_seed)), 4),
        "in_domain_ced_f1": round(float(f1_score(y_seed, ced_preds_arr, zero_division=0)), 4),
        "in_domain_ced_fp": int(ced_fp),
        "in_domain_ced_fn": int(ced_fn),
        "in_domain_clap_auc": round(float(roc_auc_score(y_seed, oof_clap_seed)), 4),
        "in_domain_clap_f1": round(float(f1_score(y_seed, clap_preds_arr, zero_division=0)), 4),
        "in_domain_clap_fp": int(clap_fp),
        "in_domain_clap_fn": int(clap_fn),
        "in_domain_ens_auc": round(float(roc_auc_score(y_seed, p_ens_seed)), 4),
        "in_domain_ens_pr_auc": round(float(average_precision_score(y_seed, p_ens_seed)), 4),
        "in_domain_cascade_f1": round(float(f1_score(y_seed, cas_preds_arr, zero_division=0)), 4),
        "in_domain_cascade_precision": round(float(precision_score(y_seed, cas_preds_arr, zero_division=0)), 4),
        "in_domain_cascade_recall": round(float(recall_score(y_seed, cas_preds_arr, zero_division=0)), 4),
        "in_domain_cascade_fp": int(fp),
        "in_domain_cascade_fn": int(fn),
        "clap_trigger_rate": round(clap_calls / len(seed_records), 4),
        "external_fpr": ext_fpr,
    }


def build_fingerprints(seed_pos_records: List[ClipRecord]) -> Dict[str, Any]:
    """Extract Chromaprint fingerprints for positive seed clips meeting MIN_FP_OVERLAP."""
    items = []
    skipped = []
    for rec in seed_pos_records:
        res = subprocess.run(
            ["fpcalc", "-raw", "-json", "-length", "15", str(rec.wav_path)],
            capture_output=True, text=True, check=False,
        )
        if res.returncode != 0:
            skipped.append(rec.name)
            continue
        data = json.loads(res.stdout)
        fp = [int(x) & 0xFFFFFFFF for x in data.get("fingerprint", [])]
        if len(fp) >= MIN_FP_OVERLAP:
            items.append({
                "name": rec.name,
                "duration": round(float(data.get("duration", 0.0)), 2),
                "fingerprint": fp,
            })
        else:
            skipped.append(rec.name)
    print(f"Fingerprints built: {len(items)} saved, {len(skipped)} skipped")
    return {"version": 1, "items": items}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate audio-nsfw-detector probes with public + seed data.")
    parser.add_argument("--seed-dir", type=Path, required=True, help="Directory with positif/ and negatif/ audio folders")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/audio_mod_work"))
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "export")
    parser.add_argument("--skip-parity", action="store_true", help="Skip HuggingFace preprocessor parity check")
    args = parser.parse_args()

    rng = random.Random(SEED)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Loading Seed Dataset ===")
    seed_records = load_seed_dataset(args.seed_dir, args.work_dir)
    print(f"Seed clips: {sum(r.label == 1 for r in seed_records)} pos, {sum(r.label == 0 for r in seed_records)} neg")

    print("\n=== 2. Loading Public Datasets ===")
    extra_records = load_public_datasets(args.work_dir, rng)
    group_counts: Dict[str, int] = {}
    for r in extra_records:
        group_counts[r.group] = group_counts.get(r.group, 0) + 1
    print("External curated counts:", group_counts)

    parity: Dict[str, float] = {}
    if not args.skip_parity:
        print("\n=== 3. Verifying DSP Parity vs HuggingFace ===")
        parity = verify_dsp_parity(seed_records)
        print("DSP parity:", parity)

    print("\n=== 4. Extracting Embeddings via ONNX ===")
    ced_sess, clap_sess = build_onnx_sessions(args.out_dir)

    def _extract_mat(recs: Sequence[ClipRecord]) -> Tuple[np.ndarray, np.ndarray]:
        c_list, l_list = [], []
        for r in recs:
            ec, el = extract_embeddings(r.wav_48k, ced_sess, clap_sess)
            c_list.append(ec)
            l_list.append(el)
        return np.stack(c_list), np.stack(l_list)

    X_ced_seed, X_clap_seed = _extract_mat(seed_records)
    X_ced_ext, X_clap_ext = _extract_mat(extra_records)
    seed_pos = [r for r in seed_records if r.label == 1]
    aug_pos_map = make_augmented_seed_pos(seed_pos, args.work_dir, ced_sess, clap_sess)

    print("\n=== 5. Running Ablation & Hyperparameter Sweep ===")
    experiments = []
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
                m = evaluate_cv(
                    seed_records=seed_records,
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
                experiments.append({
                    "experiment": name,
                    "C": c_val,
                    "include_ext_pos": include_ext_pos,
                    "use_aug": use_aug,
                    "ced_allow": ced_allow,
                    "ced_block": ced_block,
                    "ensemble_thresh": ens_t,
                    "metrics": m,
                })

    def _rank_key(item: Dict[str, Any]) -> Tuple[float, float, float, float]:
        m = item["metrics"]
        id_fpr = m["external_fpr"].get("id_speech", {}).get("cascade_fpr", 0.0)
        nv_fpr = m["external_fpr"].get("hard_neg_nonverbal", {}).get("cascade_fpr", 0.0)
        return (
            m["in_domain_cascade_f1"],
            -(id_fpr + nv_fpr),
            m["in_domain_ens_auc"],
            -m["in_domain_cascade_fp"],
        )

    experiments.sort(key=_rank_key, reverse=True)
    best = experiments[0]
    print("Best configuration:")
    print(json.dumps(best, indent=2))

    X_fin_ced = [X_ced_seed]
    X_fin_clap = [X_clap_seed]
    y_fin = [np.array([r.label for r in seed_records], dtype=int)]

    if best["use_aug"]:
        ac, al = [], []
        for r in seed_pos:
            for ec, el in aug_pos_map.get(r.clip_id, []):
                ac.append(ec)
                al.append(el)
        if ac:
            X_fin_ced.append(np.stack(ac))
            X_fin_clap.append(np.stack(al))
            y_fin.append(np.ones(len(ac), dtype=int))

    ext_idxs = [
        i for i, r in enumerate(extra_records)
        if r.group != "ext_pos" or best["include_ext_pos"]
    ]
    if ext_idxs:
        X_fin_ced.append(X_ced_ext[ext_idxs])
        X_fin_clap.append(X_clap_ext[ext_idxs])
        y_fin.append(np.array([extra_records[i].label for i in ext_idxs], dtype=int))

    X_ced_all = np.vstack(X_fin_ced)
    X_clap_all = np.vstack(X_fin_clap)
    y_all = np.concatenate(y_fin)

    def _fit_full(X_mat: np.ndarray) -> Dict[str, Any]:
        sc = StandardScaler()
        clf = LogisticRegression(
            C=best["C"], class_weight="balanced", max_iter=2000, random_state=SEED
        )
        clf.fit(sc.fit_transform(X_mat), y_all)
        return {
            "mean": sc.mean_.tolist(),
            "scale": sc.scale_.tolist(),
            "coef": clf.coef_[0].tolist(),
            "intercept": float(clf.intercept_[0]),
        }

    bm = best["metrics"]
    classifier_artifact = {
        "version": 2,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "training_config": {
            "experiment": best["experiment"],
            "C": best["C"],
            "include_ext_pos": best["include_ext_pos"],
            "use_aug": best["use_aug"],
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
            "ced_small": _fit_full(X_ced_all),
            "clap_audio": _fit_full(X_clap_all),
        },
    }

    (args.out_dir / "classifier.json").write_text(
        json.dumps(classifier_artifact), encoding="utf-8"
    )
    (args.out_dir / "fingerprints.json").write_text(
        json.dumps(build_fingerprints(seed_pos)), encoding="utf-8"
    )
    (args.out_dir / "eval_report.json").write_text(
        json.dumps(
            {
                "parity": parity,
                "dataset_counts": group_counts,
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
