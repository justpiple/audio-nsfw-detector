"""Unit tests for audio trimming, resampling, PCM normalization, and ONNX feature shapes."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from app.audio import (
    CED_SAMPLE_RATE,
    CLAP_SAMPLE_RATE,
    AudioDecoderUnavailableError,
    extract_audio_48k,
    extract_ced_features,
    extract_clap_features,
    normalize_pcm,
    resample_48k_to_16k,
    trim_and_clamp_48k,
)


def test_normalize_pcm_handles_dtypes_and_stereo():
    stereo_int16 = np.array([[16384, -16384], [32767, 32767]], dtype=np.int16)
    out = normalize_pcm(stereo_int16)
    assert out.dtype == np.float32
    assert out.shape == (2,)
    assert out[0] == pytest.approx(0.0, abs=1e-4)
    assert out[1] == pytest.approx(32767.0 / 32768.0, abs=1e-4)

    uint8_pcm = np.array([0, 128, 255], dtype=np.uint8)
    out_u8 = normalize_pcm(uint8_pcm)
    assert out_u8[0] == pytest.approx(-1.0)
    assert out_u8[1] == pytest.approx(0.0)
    assert out_u8[2] == pytest.approx(127.0 / 128.0)


def test_trim_and_clamp_removes_leading_trailing_silence():
    sr = CLAP_SAMPLE_RATE
    lead = np.zeros(int(2.0 * sr), dtype=np.float32)
    active = 0.2 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr) / sr).astype(np.float32)
    tail = np.zeros(int(1.5 * sr), dtype=np.float32)

    out = trim_and_clamp_48k(np.concatenate([lead, active, tail]), sr=sr)
    assert 47000 <= out.size <= 48000


def test_trim_and_clamp_clamps_short_and_long_audio():
    sr = CLAP_SAMPLE_RATE
    short = 0.2 * np.ones(int(0.6 * sr), dtype=np.float32)
    out_short = trim_and_clamp_48k(short, sr=sr)
    assert out_short.size == sr  # padded to 1s minimum

    long = 0.2 * np.ones(int(20 * sr), dtype=np.float32)
    out_long = trim_and_clamp_48k(long, sr=sr)
    assert out_long.size == 15 * sr  # clamped to 15s maximum


def test_resample_48k_to_16k_ratio():
    wav_48k = np.random.default_rng(0).standard_normal(48000 * 3).astype(np.float32)
    wav_16k = resample_48k_to_16k(wav_48k)
    assert wav_16k.dtype == np.float32
    assert wav_16k.shape == (16000 * 3,)


@pytest.mark.parametrize(("seconds", "expected_frames"), [(1, 101), (5, 501), (15, 1501)])
def test_ced_feature_shape_and_dtype(seconds: int, expected_frames: int):
    wav_16k = 0.1 * np.sin(
        2.0 * np.pi * 440.0 * np.arange(CED_SAMPLE_RATE * seconds) / CED_SAMPLE_RATE
    ).astype(np.float32)
    feats = extract_ced_features(wav_16k)
    assert feats.dtype == np.float32
    assert feats.shape == (1, 64, expected_frames)
    assert np.isfinite(feats).all()


@pytest.mark.parametrize("seconds", [2, 10, 15])
def test_clap_feature_shape_and_dtype(seconds: int):
    wav_48k = 0.1 * np.sin(
        2.0 * np.pi * 440.0 * np.arange(CLAP_SAMPLE_RATE * seconds) / CLAP_SAMPLE_RATE
    ).astype(np.float32)
    feats = extract_clap_features(wav_48k)
    assert feats.dtype == np.float32
    assert feats.shape == (1, 1, 1001, 64)
    assert np.isfinite(feats).all()


def test_extract_audio_48k_single_pass_and_invalid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src_wav = tmp_path / "in.wav"
    out_wav = tmp_path / "out.wav"
    pcm = (0.2 * np.sin(2.0 * np.pi * 440.0 * np.arange(16000) / 16000) * 32767.0).astype(np.int16)
    with wave.open(str(src_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())

    wav_48k = extract_audio_48k(src_wav, out_wav, max_seconds=15)
    assert wav_48k is not None
    assert wav_48k.dtype == np.float32
    assert 47000 <= wav_48k.size <= 49000

    bad_file = tmp_path / "bad.bin"
    bad_file.write_bytes(b"not media")
    assert extract_audio_48k(bad_file, tmp_path / "bad_out.wav") is None

    def _raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=20)

    monkeypatch.setattr("app.audio.subprocess.run", _raise_timeout)
    assert extract_audio_48k(src_wav, tmp_path / "timeout_out.wav") is None

    def _raise_missing(*args, **kwargs):
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr("app.audio.subprocess.run", _raise_missing)
    with pytest.raises(AudioDecoderUnavailableError):
        extract_audio_48k(src_wav, tmp_path / "missing_out.wav")


@pytest.mark.integration
def test_onnx_sessions_accept_extracted_features():
    ced_path = Path("export/ced_small.onnx")
    clap_path = Path("export/clap_audio.onnx")
    if not ced_path.exists() or not clap_path.exists():
        pytest.skip("ONNX export files not present")

    wav_48k = 0.2 * np.sin(
        2.0 * np.pi * 440.0 * np.arange(CLAP_SAMPLE_RATE * 2) / CLAP_SAMPLE_RATE
    ).astype(np.float32)
    wav_16k = resample_48k_to_16k(wav_48k)

    ced_sess = ort.InferenceSession(str(ced_path), providers=["CPUExecutionProvider"])
    ced_out = ced_sess.run(None, {ced_sess.get_inputs()[0].name: extract_ced_features(wav_16k)})[0]
    assert ced_out.shape == (1, 384)

    clap_sess = ort.InferenceSession(str(clap_path), providers=["CPUExecutionProvider"])
    clap_out = clap_sess.run(
        None, {clap_sess.get_inputs()[0].name: extract_clap_features(wav_48k)}
    )[0]
    assert clap_out.shape == (1, 512)


@pytest.mark.integration
def test_pipeline_scores_15s_audio_without_onnx_shape_error():
    from app.config import Settings
    from app.inference import AudioModerationPipeline

    export_src = Path("export")
    if not (export_src / "ced_small.onnx").exists():
        pytest.skip("ONNX export files not present")

    settings = Settings(
        export_dir=export_src,
        defaults_dir=export_src,
        ced_model_path=export_src / "ced_small.onnx",
        clap_model_path=export_src / "clap_audio.onnx",
        classifier_path=export_src / "classifier.json",
        fingerprints_path=export_src / "fingerprints.json",
        fp_similarity_thresh=0.85,
        max_upload_mb=5.0,
        max_audio_seconds=15,
        ort_threads=2,
        log_level="INFO",
        auto_download_models=False,
    )
    pipeline = AudioModerationPipeline(settings)

    wav_48k_15s = 0.2 * np.sin(
        2.0 * np.pi * 440.0 * np.arange(CLAP_SAMPLE_RATE * 15) / CLAP_SAMPLE_RATE
    ).astype(np.float32)
    wav_16k_15s = resample_48k_to_16k(wav_48k_15s)

    p_ced = pipeline.score_ced(wav_16k_15s)
    p_clap = pipeline.score_clap(wav_48k_15s)
    assert 0.0 <= p_ced <= 1.0
    assert 0.0 <= p_clap <= 1.0
