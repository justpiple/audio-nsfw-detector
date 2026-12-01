# Audio NSFW Detector

A lightweight, CPU-only **NSFW audio detection microservice** built with FastAPI and ONNX Runtime. Originally built to stop people from spamming cursed **WhatsApp audio stickers** (prank soundboards, NSFW vocalizations) in real time without melting a cheap VPS.

> **Okay, ngl. this is lowkey overengineered.**  
> Did we really need Chromaprint acoustic hashing, hand-rolled pure-NumPy Mel-spectrogram DSP, _and_ a two-stage neural cascade (`CED-Small` → `CLAP`) just to vibe-check 5-second WhatsApp stickers? Probably not. Was it way too much fun to optimize below 500 MB RAM so we didn't have to pay for a GPU box? Absolutely.

---

## How It Works

For the nerdy deep-dive (concurrency model, sliding windows, and threadpool execution), check out [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```mermaid
flowchart TD
    A["POST /predict (file <= 5 MB, optional auto_blacklist)"] --> B["Single-Pass ffmpeg -> mono 48 kHz WAV (max 15s)"]
    B -->|No valid audio stream| Z0["ALLOW (layer: no_audio)"]
    B -->|Valid audio| C["Layer 1: Chromaprint (fpcalc -raw -json -length 15)"]
    C -->|"Sliding 32-bit Hamming >= 0.85"| Z1["BLOCK (layer: fpcalc)"]
    C -->|No match| D["Layer 2: Trim Silence -> 16 kHz -> CED-Small ONNX"]
    D -->|"p_ced < 0.20"| Z2["ALLOW (layer: ced_fast)"]
    D -->|"p_ced >= 0.80"| Z3["BLOCK (layer: ced_fast)"]
    D -->|"Gray zone: 0.20 <= p_ced < 0.80"| E["Layer 3: CLAP ONNX (48 kHz) + 50:50 Weighted Ensemble"]
    E -->|"0.5 * p_clap + 0.5 * p_ced >= 0.50"| Z4["BLOCK (layer: cascade)"]
    E -->|"0.5 * p_clap + 0.5 * p_ced < 0.50"| Z5["ALLOW (layer: cascade)"]
    Z3 -->|"auto_blacklist=true & len(fp) >= 8"| F["Atomic append to fingerprints.json"]
    Z4 -->|"auto_blacklist=true & len(fp) >= 8"| F
```

1. **Single-Pass Media Decode ([`app/audio.py`](app/audio.py))**: Extracts mono 48 kHz PCM WAV capped at `MAX_AUDIO_SECONDS` (default `15s`) in one `ffmpeg` shot. Muted videos/GIFs with no audio track get an instant pass (`decision: "allow"`, `layer: "no_audio"`).
2. **Layer 1 — Acoustic Fingerprinting ([`app/fingerprint.py`](app/fingerprint.py))**: Runs `fpcalc` and computes sliding 32-bit bitwise Hamming similarity against [`export/fingerprints.json`](export/fingerprints.json) (`min_overlap = 8`). Anything `>= 0.85` gets insta-yeeted (`decision: "block"`) before the neural models even wake up. Ultra-short clips (`< ~1.5s`) can't produce 8 Chromaprint subfingerprints (`9/15` positive seed clips are indexed), so they just fall through to Layer 2.
3. **Layer 2 — Fast Classifier (`ced_small.onnx` @ 16 kHz)**: Trims dead air (`|x| > 0.01`, min `0.5s` active), clamps duration to `1s–15s`, polyphase-resamples `48 kHz -> 16 kHz`, builds HTK 64-bin log-Mel spectrograms (`AmplitudeToDB(top_db=120)`), and scores the 384-d embedding via a `StandardScaler` + `LogisticRegression` head in [`export/classifier.json`](export/classifier.json). Clips `> 10s` (`CED_MAX_FRAMES = 1000`) are sliced into 50%-overlapping 10s windows and max-pooled so sneaky audio at the end doesn't slip past.
4. **Layer 3 — Gray-Zone Backup (`clap_audio.onnx` @ 48 kHz)**: Only called in when `CED-Small` is unsure (`0.20 <= p_ced < 0.80`). Repeat-pads/windows to 10s (`480,000` samples), computes Slaney 64-bin log-Mel spectrograms (`50–14000 Hz`), scores the 512-d embedding, and settles it with `0.5 * p_clap + 0.5 * p_ced >= 0.50`.

---

## Quick Start (Docker Compose)

1. **Zero-Manual Model Bootstrap:**
   By default, the Docker image bundles `export/classifier.json` and `export/fingerprints.json` in `/app/defaults/` and automatically downloads `ced_small.onnx` (~82 MB) and `clap_audio.onnx` (~111 MB) from [GitHub Releases](https://github.com/justpiple/audio-nsfw-detector/releases/tag/v1.0.0) into the persistent `model_cache` volume on first startup (`AUTO_DOWNLOAD_MODELS=true`), verifying SHA-256 checksums automatically.

   - **Optional — Pre-populate or export locally:**
     ```bash
     python3 scripts/export_models.py --export-dir ./export
     ```
     > Exporting from HuggingFace needs `torch`, `transformers`, `onnx`, and `onnxruntime`. Once exported, the runtime container only uses `requirements.txt`.

2. **Internal Container Networking (No Host Ports Published):**
   `docker-compose.yml` intentionally omits host `ports:` and uses `expose: ["8000"]` so the service stays private inside Docker networks:
   - **Same Compose stack:** Other services call `http://audio-nsfw-detector:8000/predict` via Docker internal DNS.
   - **Separate stacks / external network:** Attach both services to a shared external Docker network (or enable your orchestrator's shared network option) and call `http://audio-nsfw-detector:8000/predict`.

3. **Run & Verify:**
   ```bash
   cp .env.example .env
   docker compose up -d --build
   # Verify internally without exposing port 8000 to the host:
   docker compose exec audio-nsfw-detector python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/health').read().decode())"
   ```
   *(For temporary local host access during debugging, run `docker compose run --rm -p 127.0.0.1:8000:8000 audio-nsfw-detector`.)*

---

## Configuration

All runtime knobs live in environment variables (see [`.env.example`](.env.example)):

| Variable                    | Default                                | Description                                                                                           |
| :-------------------------- | :------------------------------------- | :---------------------------------------------------------------------------------------------------- |
| `EXPORT_DIR`                | `export` (`Dockerfile`: `/app/export`) | Directory containing `ced_small.onnx`, `clap_audio.onnx`, and `classifier.json`.                      |
| `DEFAULTS_DIR`              | `/app/defaults`                        | Bundled image directory used to seed missing JSON artifacts into empty volumes.                       |
| `FINGERPRINTS_PATH`         | `<EXPORT_DIR>/fingerprints.json` (`Dockerfile`: `/app/data/fingerprints.json`) | Path to writable Layer 1 blacklist JSON store.                                   |
| `AUTO_DOWNLOAD_MODELS`      | `true`                                 | Automatically download missing ONNX models on startup with atomic write + SHA-256 verification.       |
| `CED_MODEL_URL` / `CLAP_MODEL_URL` | Release `v1.0.0` URLs           | Source URLs for automatic model downloads.                                                            |
| `CED_MODEL_SHA256` / `CLAP_MODEL_SHA256` | Release `v1.0.0` SHA-256    | Optional SHA-256 overrides for custom model URLs.                                                     |
| `FP_SIMILARITY_THRESH`      | `0.85`                                 | Minimum sliding Hamming similarity (`0.0–1.0`) for a Layer 1 `fpcalc` block.                          |
| `MAX_UPLOAD_MB`             | `5`                                    | Maximum upload size in MB (`413 PAYLOAD_TOO_LARGE` if someone tries sending a whole mixtape).         |
| `MAX_AUDIO_SECONDS`         | `15`                                   | Maximum decoded audio duration passed to `ffmpeg` and `fpcalc`.                                       |
| `MAX_CONCURRENT_JOBS`       | `2`                                    | Async semaphore limit for concurrent inference/decoding jobs.                                         |
| `JOB_QUEUE_TIMEOUT_SECONDS` | `15`                                   | Max wait time for a concurrency slot before returning `503 SERVICE_UNAVAILABLE`.                      |
| `OMP_NUM_THREADS`           | `2`                                    | Intra-op thread count for ONNX Runtime CPU sessions (capped to container CPU quota).                  |
| `LOG_LEVEL`                 | `INFO`                                 | Structured JSON log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`).                          |
| `CORS_ORIGINS`              | _(empty)_                              | Comma-separated allowed CORS origins (disabled when empty).                                           |
| `CED_ALLOW_THRESH`          | _(from `classifier.json`)_             | Optional override for fast-allow cutoff (`p_ced < thresh`).                                           |
| `CED_BLOCK_THRESH`          | _(from `classifier.json`)_             | Optional override for fast-block cutoff (`p_ced >= thresh`).                                          |
| `ENSEMBLE_BLOCK_THRESH`     | _(from `classifier.json`)_             | Optional override for Layer 3 weighted ensemble block cutoff.                                         |
| `W_CED` / `W_CLAP`          | _(from `classifier.json`)_             | Optional overrides for Layer 3 ensemble weights.                                                      |

---

## API Reference

Every endpoint replies with a clean `ApiResponse[T]` envelope (`success`, `message`, `data`, `error`, `meta`) and echoes `X-Request-ID`. Errors (`404`, `413`, `422`, `500`) return `success: false`, `data: null`, and `error: { "code": "...", "details": ... }`.

### `GET /health`, `GET /health/live`, `GET /health/ready`

- `GET /health/live`: Lightweight liveness probe (`200`).
- `GET /health/ready`: Readiness probe returning `503` if ONNX sessions or `ffmpeg` are unavailable.
- `GET /health`: Reports service status (`ok` / `degraded`), loaded ONNX sessions, system binary checks (`ffmpeg`, `fpcalc`), active fingerprint count, classifier metadata, and active cascade thresholds.

### `POST /predict`

Upload a clip via multipart (`file`) with optional form params:

- `auto_blacklist` (`bool`, default `false`): When `true` and the neural cascade (`ced_fast` or `cascade`) blocks a clip that has a usable Chromaprint vector (`>= 8` subfingerprints), saves its fingerprint into `export/fingerprints.json` as `<name>_<sha1_8>`. Next time someone re-uploads or re-encodes that same meme, Layer 1 blocks it instantly.
- `name` (`str`, optional): Base label used when `auto_blacklist=true` (defaults to the uploaded filename).

```bash
curl -s -F "file=@sample.mp3" -F "auto_blacklist=true" http://127.0.0.1:8000/predict | python3 -m json.tool
```

Example response:

```json
{
  "success": true,
  "message": "Audio classified as block via ced_fast",
  "data": {
    "decision": "block",
    "score": 0.96412,
    "layer": "ced_fast",
    "ced_score": 0.96412,
    "clap_score": null,
    "matched": null,
    "fp_similarity": 0.421875,
    "auto_blacklisted": true,
    "auto_blacklist_name": "sample.mp3_c9192c2f",
    "latency_ms": 94.18
  },
  "error": null,
  "meta": {
    "timestamp": "2026-12-01T04:22:35.920684+00:00",
    "request_id": "a1b2c3d4e5f6",
    "latency_ms": 96.42
  }
}
```

### `GET /blacklist`

Lists metadata (`name`, `duration`, `fingerprint_length`) for everything currently in `export/fingerprints.json`.

### `POST /blacklist`

Multipart upload (`file`, optional `name`) to manually ban an audio clip—decodes it, requires `>= 8` Chromaprint subfingerprints (returns `422` otherwise), deduplicates identical fingerprints, and saves atomically under lock.

### `DELETE /blacklist/{name}`

Unbans an entry by `name` from the in-memory index and writes atomically to `export/fingerprints.json` (`404` with `error.code: "NOT_FOUND"` if it's not there).

---

## Model Training & Validation Metrics

The bundled linear probes in [`export/classifier.json`](export/classifier.json) (`version: 3`, `C = 0.1`, per-window `max_prob` MIL training matching production inference) were trained and evaluated via [`scripts/colab_train.py`](scripts/colab_train.py) using strict anti-leakage 5-fold `StratifiedGroupKFold` + Nested Cross-Validation (Chromaprint acoustic grouping + augmentations applied strictly inside training folds):

- **In-Domain Seed Clips:** `15` positive (disruptive/NSFW/soundboard clips, `29` total acoustic groups across `31` clips) + `16` negative (normal compressed voice notes, laughter, borderline safe clips), plus `45` in-fold codec/gain augmentations (`libopus` 16–24 kbps) on positive training splits.
- **Indonesian Speech Negatives (`70` clips):** Sampled from [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) (`id_id`), crushed through `libopus 24 kbps`.
- **Nonverbal Hard Negatives (`156` clips):** Laughing, crying, screaming, coughing, sneezing, yawning, and sighing from [`deeplyinc/Nonverbal-Vocalization-Dataset`](https://github.com/deeplyinc/Nonverbal-Vocalization-Dataset), [`lmms-lab-audio/vocalsound`](https://huggingface.co/datasets/lmms-lab-audio/vocalsound), and [`maxF6YsK/non_speech_human_sounds`](https://huggingface.co/datasets/maxF6YsK/non_speech_human_sounds), transcoded via `libopus 24 kbps` so normal human noises don't trigger false alarms.
- **Environmental / SFX Negatives (`60` clips):** Sampled from [`ashraq/esc50`](https://huggingface.co/datasets/ashraq/esc50), transcoded via `libopus 24 kbps`.
- **Ablation Lesson Learned:** Mixing in external studio-quality _moaning_ clips as positives increased false positives on external nonverbal/ESC-50 negatives (`6/286` vs `0/286`) and lowered Nested CV generalization (`0.6914` vs `0.8044` F1) compared to codec-aligned in-fold augmentation.

### Out-of-Fold Cross-Validation Summary ([`export/eval_report.json`](export/eval_report.json))

| Strategy                      | In-Domain AUC | In-Domain PR-AUC | In-Domain F1 |     Prec / Rec      |  FP / FN  | Indonesian Speech FPR (70) | Nonverbal FPR (156) | ESC-50 FPR (60) | CLAP Trigger Rate |
| :---------------------------- | :-----------: | :--------------: | :----------: | :-----------------: | :-------: | :------------------------: | :-----------------: | :-------------: | :---------------: |
| `CED-Small` only (`0.50`)     |    0.7542     |        —         |    0.6923    |          —          |   2 / 6   |        0.0% (0/70)         |    1.28% (2/156)    |   0.0% (0/60)   |        0%         |
| `CLAP Audio` only (`0.50`)    |    0.8583     |        —         |    0.7857    |          —          |   2 / 4   |        0.0% (0/70)         |    1.28% (2/156)    |  5.00% (3/60)   |       100%        |
| **3-Layer ML Cascade (`v3`)** |  **0.8417**   |    **0.8786**    |  **0.7857**  | **0.8462 / 0.7333** | **2 / 4** |      **0.0% (0/70)**       |  **0.0% (0/156)**   | **0.0% (0/60)** |    **45.16%**     |

> **Nested CV (5-fold outer / 3-fold inner):** `F1 = 0.8044 ± 0.2472`, `AUC = 0.9225 ± 0.0950`. All `4` out-of-fold false negatives in the neural cascade have usable Chromaprint lengths (`>= 9` subfingerprints) and are indexed in [`export/fingerprints.json`](export/fingerprints.json) for Layer 1 matching.

### Measured Runtime Footprint (ONNX Runtime CPU, `OMP_NUM_THREADS=2`, 10s Audio)

- **DSP Parity vs HuggingFace Preprocessors:** `5.72e-4` max abs diff (`CED`), `6.10e-5` max abs diff (`CLAP`) — practically identical without importing PyTorch
- **Inference Latency (ONNX CPU):** `~81–88 ms` (`CED-Small`), `~105 ms` (`CLAP`)
- **Process Memory (Peak RSS):** `~278.5 MB` idle (both sessions loaded), `~379.0 MB` peak during inference (`~450–500 MB` total container footprint under `1g` limit with `--workers 1` and `MAX_CONCURRENT_JOBS=2`)

---

## Local Development, Testing & Retraining

### Local Setup

Install `ffmpeg` and `chromaprint` (`fpcalc`) on your machine, then grab the dev deps and run the checks:

```bash
uv sync
uv run pytest -v
uv run ruff format --check app scripts tests
uv run ruff check app scripts tests
uv run mypy app scripts
```

### Training Custom Linear Probes (CPU)

Drop your own labeled clips into:

- `dataset/positif/` — stuff that should get blocked (`label=1`)
- `dataset/negatif/` — normal safe audio (`label=0`)
- `dataset/hard_negatif/` _(optional)_ — tricky safe clips (speech, laughter, SFX) injected only into training folds to keep false positives at zero

Then run:

```bash
python3 scripts/train_probe.py --dataset-dir ./dataset --export-dir ./export --build-fingerprints
```

### Full Public-Corpus Curation & DSP Parity Verification

- Full public-dataset curation, ablation sweep, and artifact export: [`scripts/colab_train.py`](scripts/colab_train.py) (`python3 scripts/colab_train.py --seed-dir ./dataset --out-dir ./export`)
- Standalone NumPy vs HuggingFace DSP parity check (requires `torch` + `transformers`): [`scripts/verify_dsp_parity.py`](scripts/verify_dsp_parity.py)
