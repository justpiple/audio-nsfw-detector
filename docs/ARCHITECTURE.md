# Architecture & Engineering Design

## 1. System Overview

`audio-nsfw-detector` is a CPU-only, real-time audio moderation service designed to classify compressed voice notes, soundboards, and video/audio clips with low tail latency and bounded memory usage (< 500 MB peak RSS under default settings).

```mermaid
flowchart TD
    A["POST /predict (multipart file, optional auto_blacklist)"] --> B["Stream upload with MAX_UPLOAD_MB guard"]
    B --> C["Acquire concurrency semaphore + threadpool"]
    C --> D["Single-pass ffmpeg decode -> mono 48 kHz WAV (max 15s)"]
    D -->|No valid audio stream| Z0["ALLOW (layer: no_audio)"]
    D -->|Valid audio| E["Layer 1: fpcalc Chromaprint"]
    E -->|"Hamming similarity >= 0.85"| Z1["BLOCK (layer: fpcalc)"]
    E -->|No match| F["Layer 2: Trim silence -> 16 kHz -> CED-Small ONNX"]
    F -->|"p_ced < ced_allow_thresh"| Z2["ALLOW (layer: ced_fast)"]
    F -->|"p_ced >= ced_block_thresh"| Z3["BLOCK (layer: ced_fast)"]
    F -->|"Gray zone"| G["Layer 3: CLAP ONNX (48 kHz) + Weighted Ensemble"]
    G -->|"p_ens >= ensemble_block_thresh"| Z4["BLOCK (layer: cascade)"]
    G -->|"p_ens < ensemble_block_thresh"| Z5["ALLOW (layer: cascade)"]
    Z3 -->|"If auto_blacklist=true & len(fp) >= 8"| H["Persist fingerprint atomically"]
    Z4 -->|"If auto_blacklist=true & len(fp) >= 8"| H
```

---

## 2. Layer-by-Layer Design

### Layer 0 — Upload Guard & Single-Pass Media Decode
* Uploads are streamed in 64 KiB chunks to a temporary directory and immediately aborted with HTTP `413` if `MAX_UPLOAD_MB` is exceeded. Uploaded filenames are sanitized to a safe extension before writing to disk.
* [`app/audio.py`](../app/audio.py) invokes `ffmpeg` in a single pass (`-vn -ac 1 -ar 48000 -t 15 -c:a pcm_s16le`) instead of spawning a separate `ffprobe` process first. Muted videos, GIFs, or media without an audio stream exit gracefully as `decision: "allow", layer: "no_audio"`.

### Layer 1 — Chromaprint Acoustic Fingerprinting ([`app/fingerprint.py`](../app/fingerprint.py))
* Runs `fpcalc -raw -json -length 15` and evaluates sliding 32-bit bitwise Hamming similarity using a 256-entry popcount lookup table (`min_overlap = 8`).
* `FingerprintStore` keeps the index in memory protected by a `threading.Lock` and writes mutations atomically via `tempfile.mkstemp` + `os.fsync` + `os.replace`.
* Supports manual additions (`POST /blacklist`), inspection (`GET /blacklist`), removal (`DELETE /blacklist/{name}`), duplicate fingerprint suppression, and automatic persistence from `POST /predict` when `auto_blacklist=true`.
* **Short-clip limitation:** Chromaprint requires roughly >= 1.5–2.0s of non-stationary audio (`>= 8` subfingerprints). Very short clips return an empty/short fingerprint and naturally fall through to Layer 2.

### Layer 2 & 3 — Pure-NumPy DSP + ONNX Cascade ([`app/audio.py`](../app/audio.py), [`app/inference.py`](../app/inference.py))
* **Zero PyTorch in runtime:** `extract_ced_features` (HTK 64-bin log-Mel at 16 kHz, `AmplitudeToDB(top_db=120)`) and `extract_clap_features` (repeatpad to 10s at 48 kHz, Slaney 64-bin log-Mel `50–14000 Hz`) are implemented directly in `numpy` and `scipy`.
* Both ONNX encoders produce frozen embeddings (`384`-d for CED-Small, `512`-d for CLAP Audio) scored by calibrated `StandardScaler` + `LogisticRegression` probes stored in [`export/classifier.json`](../export/classifier.json).
* Clips longer than 10s (`CED_MAX_FRAMES = 1000` or `CLAP_MAX_SAMPLES = 480000`) are evaluated across 50%-overlapping 10s windows using max-pooling so an offending segment near the end of a 15s clip is not diluted.

---

## 3. Artifact Formats

* **[`export/classifier.json`](../export/classifier.json)**: Stores `version`, `exported_at`, default `cascade` thresholds/weights, and `models.{ced_small,clap_audio}` parameters (`mean`, `scale`, `coef`, `intercept`). Environment variables (`CED_ALLOW_THRESH`, `CED_BLOCK_THRESH`, `ENSEMBLE_BLOCK_THRESH`, `W_CED`, `W_CLAP`) can override the stored cascade values at startup without retraining.
* **[`export/fingerprints.json`](../export/fingerprints.json)**: Stores `version` and `items` (`name`, `duration`, `fingerprint` array of unsigned 32-bit Chromaprint integers).

---

## 4. Concurrency & Resource Model

* **Non-blocking Event Loop:** FastAPI `async def` routes handle async multipart streaming, then acquire `asyncio.Semaphore(MAX_CONCURRENT_JOBS)` with a bounded timeout (`JOB_QUEUE_TIMEOUT_SECONDS`, returning `503` under burst saturation) and execute CPU/subprocess work inside `starlette.concurrency.run_in_threadpool`. Health checks (`/health/live`, `/health/ready`, `/health`) remain responsive while inference runs.
* **Per-Model Session Locks & Warmup:** Separate `threading.Lock` guards (`_ced_lock`, `_clap_lock`) serialize calls into each ONNX Runtime session without blocking the other encoder, and a startup `warmup()` pass avoids first-request cold-start spikes.
* **Auto-Bootstrap & Single-Worker Process Model:** Container startup runs `python -m app.bootstrap` to seed default JSON artifacts and atomically download missing ONNX encoders with SHA-256 verification. Deployments use `--workers 1` with `OMP_NUM_THREADS=2` (capped to container CPU quota) so the two ONNX sessions are loaded once into RAM (~278 MB idle, ~379 MB peak during inference).
