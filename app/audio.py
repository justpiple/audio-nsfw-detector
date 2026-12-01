"""Audio decoding, preprocessing, and pure NumPy/SciPy Mel-spectrogram extractors.

Reimplements exact feature extraction for CED-Small (torchaudio MelSpectrogram +
AmplitudeToDB) and CLAP (HuggingFace ClapFeatureExtractor with repeatpad +
Slaney Mel filterbank) with zero PyTorch dependencies.
"""

from __future__ import annotations

import logging
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, windows

logger = logging.getLogger(__name__)

CLAP_SAMPLE_RATE = 48000
CED_SAMPLE_RATE = 16000
CLAP_MAX_SAMPLES = 480000  # 10s * 48 kHz


class AudioDecoderUnavailableError(RuntimeError):
    """Raised when the ffmpeg system binary cannot be executed."""


def normalize_pcm(data: np.ndarray) -> np.ndarray:
    """Convert raw wavfile array to 1D mono float32 in [-1.0, 1.0]."""
    if data.ndim > 1:
        data = data.mean(axis=1)

    if data.dtype == np.int16:
        wav = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        wav = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        wav = (data.astype(np.float32) - 128.0) / 128.0
    else:
        wav = data.astype(np.float32)

    return np.ascontiguousarray(np.clip(wav, -1.0, 1.0), dtype=np.float32)


def _normalize_pcm(data: np.ndarray) -> np.ndarray:
    return normalize_pcm(data)


def extract_audio_48k(
    input_path: Path,
    output_wav_path: Path,
    max_seconds: int = 15,
) -> np.ndarray | None:
    """Extract mono 48 kHz WAV (capped at max_seconds) via single-pass ffmpeg.

    Returns None when the media contains no valid audio stream or decoding fails.
    Raises AudioDecoderUnavailableError if ffmpeg cannot be spawned.
    """
    try:
        conv = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(input_path),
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
                str(output_wav_path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except FileNotFoundError as exc:
        logger.error("ffmpeg binary not found on PATH")
        raise AudioDecoderUnavailableError("ffmpeg binary not found on PATH") from exc
    except OSError as exc:
        logger.error("Failed to execute ffmpeg", extra={"error": str(exc)})
        raise AudioDecoderUnavailableError(f"Failed to execute ffmpeg: {exc}") from exc
    except subprocess.TimeoutExpired:
        logger.warning("ffmpeg audio extraction timed out", extra={"input_path": str(input_path)})
        return None

    if conv.returncode != 0 or not output_wav_path.exists() or output_wav_path.stat().st_size <= 44:
        logger.info(
            "No valid audio stream extracted",
            extra={
                "input_path": str(input_path),
                "returncode": conv.returncode,
                "stderr": conv.stderr.strip(),
            },
        )
        return None

    try:
        sr, data = wavfile.read(output_wav_path)
    except (ValueError, OSError) as exc:
        logger.warning("Failed to read decoded WAV", extra={"error": str(exc)})
        return None

    if sr != CLAP_SAMPLE_RATE or data.size == 0:
        return None

    wav = normalize_pcm(data)
    if wav.size == 0:
        return None
    return wav


def trim_and_clamp_48k(
    wav: np.ndarray,
    sr: int = CLAP_SAMPLE_RATE,
    silence_thresh: float = 0.01,
    min_active_s: float = 0.5,
    min_duration_s: float = 1.0,
    max_duration_s: int = 15,
) -> np.ndarray:
    """Trim leading/trailing silence (if >= min_active_s active) and clamp to [1s, 15s]."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        return np.zeros(int(min_duration_s * sr), dtype=np.float32)

    active = np.flatnonzero(np.abs(wav) > silence_thresh)
    if active.size > 0:
        trimmed = wav[active[0] : active[-1] + 1]
        if trimmed.size >= int(min_active_s * sr):
            wav = trimmed

    min_samples = int(min_duration_s * sr)
    max_samples = int(max_duration_s * sr)
    if wav.size > max_samples:
        wav = wav[:max_samples]
    elif wav.size < min_samples:
        wav = np.pad(wav, (0, min_samples - wav.size), mode="constant", constant_values=0.0)

    return np.ascontiguousarray(wav, dtype=np.float32)


def resample_48k_to_16k(wav_48k: np.ndarray) -> np.ndarray:
    """Polyphase downsample from 48 kHz to 16 kHz (exact 3:1 ratio)."""
    wav_16k = resample_poly(np.asarray(wav_48k, dtype=np.float32), up=1, down=3)
    return np.ascontiguousarray(wav_16k, dtype=np.float32)


def _hz_to_mel_htk(freq: np.ndarray | float) -> np.ndarray:
    return np.asarray(
        2595.0 * np.log10(1.0 + np.asarray(freq, dtype=np.float64) / 700.0),
        dtype=np.float64,
    )


def _mel_to_hz_htk(mels: np.ndarray | float) -> np.ndarray:
    return np.asarray(
        700.0 * (10.0 ** (np.asarray(mels, dtype=np.float64) / 2595.0) - 1.0),
        dtype=np.float64,
    )


def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray:
    f = np.asarray(freq, dtype=np.float64)
    min_log_hz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    mels = 3.0 * f / 200.0
    mask = f >= min_log_hz
    mels = np.where(
        mask,
        min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep,
        mels,
    )
    return mels


def _mel_to_hz_slaney(mels: np.ndarray | float) -> np.ndarray:
    m = np.asarray(mels, dtype=np.float64)
    min_log_hz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freqs = 200.0 * m / 3.0
    mask = m >= min_log_mel
    freqs = np.where(mask, min_log_hz * np.exp(logstep * (m - min_log_mel)), freqs)
    return freqs


def _build_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
    mel_scale: str,
    norm: str | None,
) -> np.ndarray:
    """Build triangular Mel filterbank matrix of shape (n_fft // 2 + 1, n_mels)."""
    n_freqs = n_fft // 2 + 1
    all_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)

    if mel_scale == "htk":
        m_min = float(_hz_to_mel_htk(f_min))
        m_max = float(_hz_to_mel_htk(f_max))
        f_pts = _mel_to_hz_htk(np.linspace(m_min, m_max, n_mels + 2))
    elif mel_scale == "slaney":
        m_min = float(_hz_to_mel_slaney(f_min))
        m_max = float(_hz_to_mel_slaney(f_max))
        f_pts = _mel_to_hz_slaney(np.linspace(m_min, m_max, n_mels + 2))
    else:
        raise ValueError(f"Unsupported mel_scale: {mel_scale}")

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[np.newaxis, :] - all_freqs[:, np.newaxis]
    down_slopes = (-slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))

    if norm == "slaney":
        enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
        fb *= enorm[np.newaxis, :]
    elif norm is not None:
        raise ValueError(f"Unsupported norm: {norm}")

    return np.asarray(fb, dtype=np.float32)


@lru_cache(maxsize=4)
def _hann_window(win_length: int) -> np.ndarray:
    # Periodic Hann window matches torch.hann_window(win_length, periodic=True)
    return np.asarray(windows.hann(win_length, sym=False), dtype=np.float32)


@lru_cache(maxsize=1)
def _ced_mel_fb() -> np.ndarray:
    # Matches torchaudio.transforms.MelSpectrogram defaults: htk, norm=None, f_max=8000
    return _build_mel_filterbank(
        sr=CED_SAMPLE_RATE,
        n_fft=512,
        n_mels=64,
        f_min=0.0,
        f_max=8000.0,
        mel_scale="htk",
        norm=None,
    )


@lru_cache(maxsize=1)
def _clap_mel_fb() -> np.ndarray:
    # Matches HuggingFace ClapFeatureExtractor(truncation="rand_trunc"): slaney, norm="slaney"
    return _build_mel_filterbank(
        sr=CLAP_SAMPLE_RATE,
        n_fft=1024,
        n_mels=64,
        f_min=50.0,
        f_max=14000.0,
        mel_scale="slaney",
        norm="slaney",
    )


def _stft_power(x: np.ndarray, n_fft: int, hop_length: int, win_length: int) -> np.ndarray:
    """Compute centered power STFT (T, n_fft // 2 + 1) matching torch.stft(center=True)."""
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    pad = n_fft // 2
    padded = (
        np.pad(x, (pad, pad), mode="reflect")
        if x.size > 1
        else np.pad(x, (pad, pad), mode="constant")
    )
    x_pad = np.ascontiguousarray(padded, dtype=np.float32)

    frames = np.lib.stride_tricks.sliding_window_view(x_pad, window_shape=n_fft)[::hop_length]
    window = _hann_window(win_length)
    spec = np.fft.rfft(frames * window, n=n_fft, axis=1)
    power = spec.real * spec.real + spec.imag * spec.imag
    return np.asarray(power, dtype=np.float32)


def extract_ced_features(wav_16k: np.ndarray) -> np.ndarray:
    """Compute CED-Small input_values tensor of shape (1, 64, time) float32.

    Matches HuggingFace ``mispeech/ced-small`` (``feature_extraction_ced.py``):
      MelSpectrogram(sr=16000, n_fft=512, win_length=512, hop_length=160,
                     n_mels=64, f_min=0, f_max=8000, center=True, power=2.0)
      + AmplitudeToDB(top_db=120)
    """
    power_spec = _stft_power(wav_16k, n_fft=512, hop_length=160, win_length=512)
    mel_spec = power_spec @ _ced_mel_fb()  # (time, 64)
    mel_db = 10.0 * np.log10(np.maximum(mel_spec, 1e-10))
    mel_db = np.maximum(mel_db, mel_db.max() - 120.0)
    return np.ascontiguousarray(mel_db.T[np.newaxis, :, :], dtype=np.float32)


def extract_clap_features(wav_48k: np.ndarray) -> np.ndarray:
    """Compute CLAP input_features tensor of shape (1, 1, 1001, 64) float32.

    Matches HuggingFace ``laion/clap-htsat-unfused`` (``ClapFeatureExtractor``):
      - repeatpad / truncate to 480000 samples (10s @ 48 kHz)
      - STFT (n_fft=1024, hop_length=480, hann, center=True, power=2.0)
      - Slaney Mel filterbank (64 bins, 50-14000 Hz)
      - log10 dB scaling without top_db clipping
    """
    wav = np.asarray(wav_48k, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        wav = np.zeros(CLAP_MAX_SAMPLES, dtype=np.float32)
    elif wav.size > CLAP_MAX_SAMPLES:
        wav = wav[:CLAP_MAX_SAMPLES]
    elif wav.size < CLAP_MAX_SAMPLES:
        n_repeat = int(CLAP_MAX_SAMPLES / wav.size)
        if n_repeat > 1:
            wav = np.tile(wav, n_repeat)
        if wav.size < CLAP_MAX_SAMPLES:
            wav = np.pad(
                wav, (0, CLAP_MAX_SAMPLES - wav.size), mode="constant", constant_values=0.0
            )

    power_spec = _stft_power(wav, n_fft=1024, hop_length=480, win_length=1024)  # (1001, 513)
    mel_spec = power_spec @ _clap_mel_fb()  # (1001, 64)
    mel_db = 10.0 * np.log10(np.maximum(mel_spec, 1e-10))
    return np.ascontiguousarray(mel_db[np.newaxis, np.newaxis, :, :], dtype=np.float32)
