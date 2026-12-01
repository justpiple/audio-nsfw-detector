"""API tests for standardized ApiResponse envelopes, guardrails, and cascade routing."""

from __future__ import annotations

import io
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_wav_bytes(duration_s: float = 2.0, freq_hz: float = 440.0, sr: int = 48000) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    pcm = (0.3 * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _assert_envelope(body: dict, *, success: bool) -> None:
    assert set(body.keys()) == {"success", "message", "data", "error", "meta"}
    assert body["success"] is success
    assert isinstance(body["message"], str)
    assert set(body["meta"].keys()) == {"timestamp", "request_id", "latency_ms"}
    if success:
        assert body["error"] is None
        assert body["data"] is not None
    else:
        assert body["data"] is None
        assert body["error"] is not None
        assert "code" in body["error"]


@pytest.fixture()
def client(tmp_path: Path):
    export_src = Path("export")
    if not (export_src / "ced_small.onnx").exists():
        pytest.skip("ONNX export files not present")

    fp_copy = tmp_path / "fingerprints.json"
    shutil.copy2(export_src / "fingerprints.json", fp_copy)

    # Keep a small max_upload_mb for fast 413 testing (0.05 MB = 51,200 bytes)
    settings = Settings(
        export_dir=export_src,
        ced_model_path=export_src / "ced_small.onnx",
        clap_model_path=export_src / "clap_audio.onnx",
        classifier_path=export_src / "classifier.json",
        fingerprints_path=fp_copy,
        fp_similarity_thresh=0.85,
        max_upload_mb=0.05,
        max_audio_seconds=15,
        ort_threads=2,
        log_level="INFO",
        ced_allow_thresh_override=None,
        ced_block_thresh_override=None,
        ensemble_block_thresh_override=None,
        w_ced_override=None,
        w_clap_override=None,
    )
    app = create_app(settings)
    with TestClient(app) as tc:
        yield tc


def test_health_endpoint(client: TestClient):
    resp = client.get("/health", headers={"X-Request-ID": "req-health-1"})
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "req-health-1"

    body = resp.json()
    _assert_envelope(body, success=True)
    assert body["meta"]["request_id"] == "req-health-1"
    data = body["data"]
    assert data["status"] == "ok"
    assert data["models_loaded"] == {"ced_small": True, "clap_audio": True}
    assert set(data["binaries_available"].keys()) == {"ffmpeg", "fpcalc"}
    assert data["fingerprint_count"] == 8
    assert data["cascade_config"]["fp_similarity_thresh"] == pytest.approx(0.85)


def test_predict_rejects_oversized_upload_413(client: TestClient):
    oversized = b"0" * (60 * 1024)  # > 0.05 MB (51,200 bytes)
    resp = client.post(
        "/predict",
        files={"file": ("big.wav", io.BytesIO(oversized), "audio/wav")},
    )
    assert resp.status_code == 413
    body = resp.json()
    _assert_envelope(body, success=False)
    assert body["error"]["code"] == "PAYLOAD_TOO_LARGE"


def test_blacklist_rejects_oversized_upload_413(client: TestClient):
    oversized = b"0" * (60 * 1024)
    resp = client.post(
        "/blacklist",
        files={"file": ("big.wav", io.BytesIO(oversized), "audio/wav")},
    )
    assert resp.status_code == 413
    body = resp.json()
    _assert_envelope(body, success=False)
    assert body["error"]["code"] == "PAYLOAD_TOO_LARGE"


def test_missing_file_returns_standardized_422_envelope(client: TestClient):
    resp = client.post("/predict")
    assert resp.status_code == 422
    body = resp.json()
    _assert_envelope(body, success=False)
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert isinstance(body["error"]["details"], list)


def test_predict_no_audio_returns_allow(client: TestClient):
    not_audio = b"not a real media stream"
    resp = client.post(
        "/predict",
        files={"file": ("empty.bin", io.BytesIO(not_audio), "application/octet-stream")},
    )
    assert resp.status_code == 200
    body = resp.json()
    _assert_envelope(body, success=True)
    assert body["data"]["decision"] == "allow"
    assert body["data"]["layer"] == "no_audio"
    assert body["data"]["score"] == 0.0


def test_predict_and_blacklist_cascade_with_mocked_fpcalc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    export_src = Path("export")
    if not (export_src / "ced_small.onnx").exists():
        pytest.skip("ONNX export files not present")

    fp_copy = tmp_path / "fingerprints.json"
    shutil.copy2(export_src / "fingerprints.json", fp_copy)

    settings = Settings(
        export_dir=export_src,
        ced_model_path=export_src / "ced_small.onnx",
        clap_model_path=export_src / "clap_audio.onnx",
        classifier_path=export_src / "classifier.json",
        fingerprints_path=fp_copy,
        fp_similarity_thresh=0.85,
        max_upload_mb=5.0,
        max_audio_seconds=15,
        ort_threads=2,
        log_level="INFO",
        ced_allow_thresh_override=None,
        ced_block_thresh_override=None,
        ensemble_block_thresh_override=None,
        w_ced_override=None,
        w_clap_override=None,
    )

    synthetic_fp = [0x13572468 + i for i in range(12)]
    monkeypatch.setattr("app.inference.extract_fpcalc", lambda *a, **kw: (2.0, synthetic_fp))
    monkeypatch.setattr("app.main.extract_fpcalc", lambda *a, **kw: (2.0, synthetic_fp))

    wav_bytes = _make_wav_bytes(duration_s=2.0, freq_hz=440.0)
    app = create_app(settings)
    with TestClient(app) as tc:
        # First predict: should pass Layer 1 and be allowed fast by CED
        r1 = tc.post("/predict", files={"file": ("tone.wav", io.BytesIO(wav_bytes), "audio/wav")})
        assert r1.status_code == 200
        b1 = r1.json()
        _assert_envelope(b1, success=True)
        assert b1["data"]["decision"] == "allow"
        assert b1["data"]["layer"] == "ced_fast"
        assert b1["data"]["ced_score"] is not None

        # Add to blacklist
        r_bl = tc.post(
            "/blacklist",
            files={"file": ("tone.wav", io.BytesIO(wav_bytes), "audio/wav")},
            data={"name": "synthetic_tone"},
        )
        assert r_bl.status_code == 200
        bl_body = r_bl.json()
        _assert_envelope(bl_body, success=True)
        assert bl_body["data"]["total_fingerprints"] == 9

        # Second predict: should immediately block at Layer 1 (fpcalc)
        r2 = tc.post("/predict", files={"file": ("tone.wav", io.BytesIO(wav_bytes), "audio/wav")})
        assert r2.status_code == 200
        b2 = r2.json()
        _assert_envelope(b2, success=True)
        assert b2["data"]["decision"] == "block"
        assert b2["data"]["layer"] == "fpcalc"
        assert b2["data"]["matched"] == "synthetic_tone"
        assert b2["data"]["fp_similarity"] == pytest.approx(1.0)


def test_predict_gray_zone_triggers_clap_cascade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    export_src = Path("export")
    if not (export_src / "ced_small.onnx").exists():
        pytest.skip("ONNX export files not present")

    fp_copy = tmp_path / "fingerprints.json"
    shutil.copy2(export_src / "fingerprints.json", fp_copy)

    # Force gray-zone by setting ced_allow_thresh=0.01, ced_block_thresh=0.99
    settings = Settings(
        export_dir=export_src,
        ced_model_path=export_src / "ced_small.onnx",
        clap_model_path=export_src / "clap_audio.onnx",
        classifier_path=export_src / "classifier.json",
        fingerprints_path=fp_copy,
        fp_similarity_thresh=0.85,
        max_upload_mb=5.0,
        max_audio_seconds=15,
        ort_threads=2,
        log_level="INFO",
        ced_allow_thresh_override=0.01,
        ced_block_thresh_override=0.99,
        ensemble_block_thresh_override=0.5,
        w_ced_override=0.5,
        w_clap_override=0.5,
    )
    monkeypatch.setattr("app.inference.extract_fpcalc", lambda *a, **kw: (2.0, []))

    wav_bytes = _make_wav_bytes(duration_s=2.0, freq_hz=440.0)
    app = create_app(settings)
    with TestClient(app) as tc:
        monkeypatch.setattr(app.state.pipeline, "score_ced", lambda *a, **kw: 0.50)
        resp = tc.post("/predict", files={"file": ("tone.wav", io.BytesIO(wav_bytes), "audio/wav")})
        assert resp.status_code == 200
        body = resp.json()
        _assert_envelope(body, success=True)
        data = body["data"]
        assert data["layer"] == "cascade"
        assert data["ced_score"] is not None
        assert data["clap_score"] is not None
        expected_ens = 0.5 * data["ced_score"] + 0.5 * data["clap_score"]
        assert data["score"] == pytest.approx(expected_ens, abs=1e-4)
        assert data["decision"] == ("block" if expected_ens >= 0.5 else "allow")


def test_predict_auto_blacklist_and_blacklist_crud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    export_src = Path("export")
    if not (export_src / "ced_small.onnx").exists():
        pytest.skip("ONNX export files not present")

    fp_copy = tmp_path / "fingerprints.json"
    shutil.copy2(export_src / "fingerprints.json", fp_copy)

    settings = Settings(
        export_dir=export_src,
        ced_model_path=export_src / "ced_small.onnx",
        clap_model_path=export_src / "clap_audio.onnx",
        classifier_path=export_src / "classifier.json",
        fingerprints_path=fp_copy,
        fp_similarity_thresh=0.85,
        max_upload_mb=5.0,
        max_audio_seconds=15,
        ort_threads=2,
        log_level="INFO",
    )

    synthetic_fp = [0x24681357 + i for i in range(12)]
    monkeypatch.setattr("app.inference.extract_fpcalc", lambda *a, **kw: (2.0, synthetic_fp))

    wav_bytes = _make_wav_bytes(duration_s=2.0, freq_hz=440.0)
    app = create_app(settings)
    with TestClient(app) as tc:
        # Mock CED score high enough to trigger ced_fast block (>= 0.85)
        monkeypatch.setattr(app.state.pipeline, "score_ced", lambda *a, **kw: 0.95)

        r1 = tc.post(
            "/predict",
            files={"file": ("troll.wav", io.BytesIO(wav_bytes), "audio/wav")},
            data={"auto_blacklist": "true", "name": "troll_clip"},
        )
        assert r1.status_code == 200
        d1 = r1.json()["data"]
        assert d1["decision"] == "block"
        assert d1["layer"] == "ced_fast"
        assert d1["auto_blacklisted"] is True
        bl_name = d1["auto_blacklist_name"]
        assert bl_name is not None and bl_name.startswith("troll_clip_")

        # Subsequent predict on the same audio should hit Layer 1 (fpcalc) immediately
        r2 = tc.post(
            "/predict",
            files={"file": ("troll.wav", io.BytesIO(wav_bytes), "audio/wav")},
            data={"auto_blacklist": "true"},
        )
        assert r2.status_code == 200
        d2 = r2.json()["data"]
        assert d2["decision"] == "block"
        assert d2["layer"] == "fpcalc"
        assert d2["matched"] == bl_name
        assert d2["auto_blacklisted"] is False

        # List blacklist contains the auto-blacklisted entry
        r_list = tc.get("/blacklist")
        assert r_list.status_code == 200
        list_data = r_list.json()["data"]
        assert list_data["total_fingerprints"] == 9
        assert any(item["name"] == bl_name for item in list_data["items"])

        # Delete the auto-blacklisted entry
        r_del = tc.delete(f"/blacklist/{bl_name}")
        assert r_del.status_code == 200
        assert r_del.json()["data"]["removed"] is True
        assert r_del.json()["data"]["total_fingerprints"] == 8

        # Deleting a non-existent entry returns 404 envelope
        r_del_404 = tc.delete("/blacklist/non_existent_entry")
        assert r_del_404.status_code == 404
        assert r_del_404.json()["error"]["code"] == "NOT_FOUND"


def test_predict_auto_blacklist_skips_when_allowed_or_short_fp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    export_src = Path("export")
    if not (export_src / "ced_small.onnx").exists():
        pytest.skip("ONNX export files not present")

    fp_copy = tmp_path / "fingerprints.json"
    shutil.copy2(export_src / "fingerprints.json", fp_copy)

    settings = Settings(
        export_dir=export_src,
        ced_model_path=export_src / "ced_small.onnx",
        clap_model_path=export_src / "clap_audio.onnx",
        classifier_path=export_src / "classifier.json",
        fingerprints_path=fp_copy,
        fp_similarity_thresh=0.85,
        max_upload_mb=5.0,
        max_audio_seconds=15,
        ort_threads=2,
        log_level="INFO",
    )

    wav_bytes = _make_wav_bytes(duration_s=2.0, freq_hz=440.0)
    app = create_app(settings)
    with TestClient(app) as tc:
        # Allowed clip with auto_blacklist=true should NOT blacklist
        monkeypatch.setattr("app.inference.extract_fpcalc", lambda *a, **kw: (2.0, [1] * 12))
        monkeypatch.setattr(app.state.pipeline, "score_ced", lambda *a, **kw: 0.05)
        r_allow = tc.post(
            "/predict",
            files={"file": ("chill.wav", io.BytesIO(wav_bytes), "audio/wav")},
            data={"auto_blacklist": "true"},
        )
        assert r_allow.status_code == 200
        assert r_allow.json()["data"]["decision"] == "allow"
        assert r_allow.json()["data"]["auto_blacklisted"] is False
        assert tc.get("/blacklist").json()["data"]["total_fingerprints"] == 8

        # Blocked short clip with empty/short fp should NOT crash and auto_blacklisted=False
        monkeypatch.setattr("app.inference.extract_fpcalc", lambda *a, **kw: (0.8, [1, 2]))
        monkeypatch.setattr(app.state.pipeline, "score_ced", lambda *a, **kw: 0.95)
        r_short = tc.post(
            "/predict",
            files={"file": ("short.wav", io.BytesIO(wav_bytes), "audio/wav")},
            data={"auto_blacklist": "true"},
        )
        assert r_short.status_code == 200
        assert r_short.json()["data"]["decision"] == "block"
        assert r_short.json()["data"]["auto_blacklisted"] is False


def test_settings_validation_rejects_invalid_values(tmp_path: Path):
    with pytest.raises(ValueError):
        Settings(
            export_dir=tmp_path,
            ced_model_path=tmp_path / "ced.onnx",
            clap_model_path=tmp_path / "clap.onnx",
            classifier_path=tmp_path / "clf.json",
            fingerprints_path=tmp_path / "fp.json",
            fp_similarity_thresh=1.5,
            max_upload_mb=5.0,
            max_audio_seconds=15,
            ort_threads=2,
            log_level="INFO",
        )
