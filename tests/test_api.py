"""API tests for standardized ApiResponse envelopes, guardrails, and cascade routing."""

from __future__ import annotations

import asyncio
import io
import json
import shutil
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio import AudioDecoderUnavailableError
from app.config import Settings
from app.main import create_app


class _DummyPort:
    def __init__(self, name: str) -> None:
        self.name = name


class _DummyOrtSession:
    """Lightweight ONNX Runtime session stand-in for CI runs without 193 MB .onnx binaries."""

    def __init__(self, model_path: str, **_kwargs: Any) -> None:
        self._dim = 384 if "ced" in Path(model_path).name else 512

    def get_inputs(self) -> list[_DummyPort]:
        return [_DummyPort("input")]

    def get_outputs(self) -> list[_DummyPort]:
        return [_DummyPort("embedding")]

    def run(self, _output_names: Any, _inputs: Any) -> list[np.ndarray]:
        return [np.zeros((1, self._dim), dtype=np.float32)]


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


def _bundled_fingerprint_count() -> int:
    data = json.loads(Path("export/fingerprints.json").read_text(encoding="utf-8"))
    return len(data["items"])


def _build_unit_settings(
    tmp_path: Path,
    *,
    max_upload_mb: float = 5.0,
    ced_allow: float | None = None,
    ced_block: float | None = None,
    ens_block: float | None = None,
    w_ced: float | None = None,
    w_clap: float | None = None,
    job_queue_timeout_seconds: float = 15.0,
) -> Settings:
    export_src = Path("export")
    work_export = tmp_path / "export"
    work_export.mkdir(parents=True, exist_ok=True)
    shutil.copy2(export_src / "classifier.json", work_export / "classifier.json")
    shutil.copy2(export_src / "fingerprints.json", work_export / "fingerprints.json")
    (work_export / "ced_small.onnx").write_bytes(b"dummy-ced-onnx")
    (work_export / "clap_audio.onnx").write_bytes(b"dummy-clap-onnx")

    return Settings(
        export_dir=work_export,
        defaults_dir=work_export,
        ced_model_path=work_export / "ced_small.onnx",
        clap_model_path=work_export / "clap_audio.onnx",
        classifier_path=work_export / "classifier.json",
        fingerprints_path=work_export / "fingerprints.json",
        fp_similarity_thresh=0.85,
        max_upload_mb=max_upload_mb,
        max_audio_seconds=15,
        ort_threads=2,
        log_level="INFO",
        ced_allow_thresh_override=ced_allow,
        ced_block_thresh_override=ced_block,
        ensemble_block_thresh_override=ens_block,
        w_ced_override=w_ced,
        w_clap_override=w_clap,
        job_queue_timeout_seconds=job_queue_timeout_seconds,
        auto_download_models=False,
    )


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("app.inference.ort.InferenceSession", _DummyOrtSession)
    settings = _build_unit_settings(tmp_path, max_upload_mb=0.05)
    app = create_app(settings)
    with TestClient(app) as tc:
        yield tc


def test_health_live_ready_and_main_endpoints(client: TestClient):
    r_live = client.get("/health/live")
    assert r_live.status_code == 200
    _assert_envelope(r_live.json(), success=True)
    assert r_live.json()["data"]["status"] == "alive"

    r_ready = client.get("/health/ready")
    assert r_ready.status_code == 200
    _assert_envelope(r_ready.json(), success=True)
    assert r_ready.json()["data"]["status"] == "ready"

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
    assert data["fingerprint_count"] == _bundled_fingerprint_count()
    assert data["cascade_config"]["fp_similarity_thresh"] == pytest.approx(0.85)


def test_health_ready_returns_503_when_ffmpeg_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("app.inference.ort.InferenceSession", _DummyOrtSession)
    monkeypatch.setattr(
        "app.main.shutil.which", lambda name: None if name == "ffmpeg" else "/usr/bin/fpcalc"
    )
    settings = _build_unit_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as tc:
        r_ready = tc.get("/health/ready")
        assert r_ready.status_code == 503
        assert r_ready.json()["data"]["status"] == "not_ready"

        r_health = tc.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["data"]["status"] == "degraded"


def test_request_id_sanitizes_unsafe_header(client: TestClient):
    resp = client.get("/health/live", headers={"X-Request-ID": "bad\nheader\tinjection"})
    assert resp.status_code == 200
    req_id = resp.headers["X-Request-ID"]
    assert "\n" not in req_id
    assert len(req_id) == 12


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


def test_predict_fast_rejects_large_content_length_413(client: TestClient):
    resp = client.post(
        "/predict",
        headers={"Content-Length": str(10 * 1024 * 1024)},
        content=iter([b"tiny"]),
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


def test_predict_returns_503_when_ffmpeg_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("app.inference.ort.InferenceSession", _DummyOrtSession)

    def _raise_missing(*_a: Any, **_kw: Any) -> Any:
        raise AudioDecoderUnavailableError("ffmpeg binary not found on PATH")

    monkeypatch.setattr("app.inference.extract_audio_48k", _raise_missing)
    settings = _build_unit_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as tc:
        resp = tc.post(
            "/predict",
            files={"file": ("tone.wav", io.BytesIO(_make_wav_bytes(1.0)), "audio/wav")},
        )
        assert resp.status_code == 503
        body = resp.json()
        _assert_envelope(body, success=False)
        assert body["error"]["code"] == "SERVICE_UNAVAILABLE"


def test_predict_returns_503_when_semaphore_busy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("app.inference.ort.InferenceSession", _DummyOrtSession)
    settings = _build_unit_settings(tmp_path, job_queue_timeout_seconds=0.05)
    app = create_app(settings)
    with TestClient(app) as tc:
        # Exhaust all semaphore permits
        app.state.job_semaphore = asyncio.Semaphore(0)
        resp = tc.post(
            "/predict",
            files={"file": ("tone.wav", io.BytesIO(_make_wav_bytes(1.0)), "audio/wav")},
        )
        assert resp.status_code == 503
        assert resp.headers.get("Retry-After") == "2"
        body = resp.json()
        _assert_envelope(body, success=False)
        assert body["error"]["code"] == "SERVICE_UNAVAILABLE"


def test_predict_and_blacklist_cascade_with_mocked_fpcalc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("app.inference.ort.InferenceSession", _DummyOrtSession)
    settings = _build_unit_settings(tmp_path)

    synthetic_fp = [0x13572468 + i for i in range(12)]
    monkeypatch.setattr("app.inference.extract_fpcalc", lambda *a, **kw: (2.0, synthetic_fp))
    monkeypatch.setattr("app.fingerprint.extract_fpcalc", lambda *a, **kw: (2.0, synthetic_fp))

    wav_bytes = _make_wav_bytes(duration_s=2.0, freq_hz=440.0)
    app = create_app(settings)
    with TestClient(app) as tc:
        monkeypatch.setattr(app.state.pipeline, "score_ced", lambda *a, **kw: 0.05)

        # First predict: should pass Layer 1 and be allowed fast by CED
        r1 = tc.post("/predict", files={"file": ("tone.wav", io.BytesIO(wav_bytes), "audio/wav")})
        assert r1.status_code == 200
        b1 = r1.json()
        _assert_envelope(b1, success=True)
        assert b1["data"]["decision"] == "allow"
        assert b1["data"]["layer"] == "ced_fast"
        assert b1["data"]["ced_score"] == pytest.approx(0.05)

        base_count = _bundled_fingerprint_count()

        # Add to blacklist
        r_bl = tc.post(
            "/blacklist",
            files={"file": ("tone.wav", io.BytesIO(wav_bytes), "audio/wav")},
            data={"name": "synthetic_tone"},
        )
        assert r_bl.status_code == 200
        bl_body = r_bl.json()
        _assert_envelope(bl_body, success=True)
        assert bl_body["data"]["added"] is True
        assert bl_body["data"]["existing_name"] is None
        assert bl_body["data"]["total_fingerprints"] == base_count + 1

        # Uploading exact duplicate fingerprint with another name reports honest duplicate metadata
        r_dup = tc.post(
            "/blacklist",
            files={"file": ("tone.wav", io.BytesIO(wav_bytes), "audio/wav")},
            data={"name": "other_name"},
        )
        assert r_dup.status_code == 200
        dup_data = r_dup.json()["data"]
        assert dup_data["added"] is False
        assert dup_data["name"] == "synthetic_tone"
        assert dup_data["existing_name"] == "synthetic_tone"
        assert dup_data["total_fingerprints"] == base_count + 1

        # Second predict: should immediately block at Layer 1 (fpcalc)
        r2 = tc.post("/predict", files={"file": ("tone.wav", io.BytesIO(wav_bytes), "audio/wav")})
        assert r2.status_code == 200
        b2 = r2.json()
        _assert_envelope(b2, success=True)
        assert b2["data"]["decision"] == "block"
        assert b2["data"]["layer"] == "fpcalc"
        assert b2["data"]["matched"] == "synthetic_tone"
        assert b2["data"]["fp_similarity"] == pytest.approx(1.0)


def test_predict_gray_zone_triggers_clap_cascade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("app.inference.ort.InferenceSession", _DummyOrtSession)
    settings = _build_unit_settings(
        tmp_path,
        ced_allow=0.01,
        ced_block=0.99,
        ens_block=0.5,
        w_ced=0.5,
        w_clap=0.5,
    )
    monkeypatch.setattr("app.inference.extract_fpcalc", lambda *a, **kw: (2.0, []))

    wav_bytes = _make_wav_bytes(duration_s=2.0, freq_hz=440.0)
    app = create_app(settings)
    with TestClient(app) as tc:
        monkeypatch.setattr(app.state.pipeline, "score_ced", lambda *a, **kw: 0.50)
        monkeypatch.setattr(app.state.pipeline, "score_clap", lambda *a, **kw: 0.70)
        resp = tc.post("/predict", files={"file": ("tone.wav", io.BytesIO(wav_bytes), "audio/wav")})
        assert resp.status_code == 200
        body = resp.json()
        _assert_envelope(body, success=True)
        data = body["data"]
        assert data["layer"] == "cascade"
        assert data["ced_score"] == pytest.approx(0.50)
        assert data["clap_score"] == pytest.approx(0.70)
        assert data["score"] == pytest.approx(0.60)
        assert data["decision"] == "block"


def test_predict_auto_blacklist_and_blacklist_crud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("app.inference.ort.InferenceSession", _DummyOrtSession)
    settings = _build_unit_settings(tmp_path)

    synthetic_fp = [0x24681357 + i for i in range(12)]
    monkeypatch.setattr("app.inference.extract_fpcalc", lambda *a, **kw: (2.0, synthetic_fp))

    wav_bytes = _make_wav_bytes(duration_s=2.0, freq_hz=440.0)
    app = create_app(settings)
    with TestClient(app) as tc:
        monkeypatch.setattr(app.state.pipeline, "score_ced", lambda *a, **kw: 0.95)

        r1 = tc.post(
            "/predict",
            files={"file": ("troll.wav", io.BytesIO(wav_bytes), "audio/wav")},
            data={"auto_blacklist": "true", "name": "../../troll?clip#1"},
        )
        assert r1.status_code == 200
        d1 = r1.json()["data"]
        assert d1["decision"] == "block"
        assert d1["layer"] == "ced_fast"
        assert d1["auto_blacklisted"] is True
        bl_name = d1["auto_blacklist_name"]
        assert bl_name is not None
        assert bl_name.startswith("troll_clip_1_")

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

        base_count = _bundled_fingerprint_count()

        # List blacklist contains the auto-blacklisted entry
        r_list = tc.get("/blacklist")
        assert r_list.status_code == 200
        list_data = r_list.json()["data"]
        assert list_data["total_fingerprints"] == base_count + 1
        assert any(item["name"] == bl_name for item in list_data["items"])

        # Delete the auto-blacklisted entry
        r_del = tc.delete(f"/blacklist/{bl_name}")
        assert r_del.status_code == 200
        assert r_del.json()["data"]["removed"] is True
        assert r_del.json()["data"]["total_fingerprints"] == base_count

        # Deleting a non-existent entry returns 404 envelope
        r_del_404 = tc.delete("/blacklist/non_existent_entry")
        assert r_del_404.status_code == 404
        assert r_del_404.json()["error"]["code"] == "NOT_FOUND"


def test_predict_auto_blacklist_skips_when_allowed_or_short_fp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("app.inference.ort.InferenceSession", _DummyOrtSession)
    settings = _build_unit_settings(tmp_path)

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
        assert (
            tc.get("/blacklist").json()["data"]["total_fingerprints"]
            == _bundled_fingerprint_count()
        )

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


def test_unhandled_exception_returns_500_envelope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("app.inference.ort.InferenceSession", _DummyOrtSession)
    settings = _build_unit_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app, raise_server_exceptions=False) as tc:
        monkeypatch.setattr(
            app.state.pipeline,
            "predict",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        resp = tc.post(
            "/predict",
            files={"file": ("tone.wav", io.BytesIO(_make_wav_bytes(1.0)), "audio/wav")},
        )
        assert resp.status_code == 500
        body = resp.json()
        _assert_envelope(body, success=False)
        assert body["error"]["code"] == "INTERNAL_SERVER_ERROR"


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


@pytest.mark.integration
def test_integration_real_onnx_predict(tmp_path: Path):
    export_src = Path("export")
    if (
        not (export_src / "ced_small.onnx").exists()
        or not (export_src / "clap_audio.onnx").exists()
    ):
        pytest.skip("Real ONNX export files not present")

    fp_copy = tmp_path / "fingerprints.json"
    shutil.copy2(export_src / "fingerprints.json", fp_copy)
    settings = Settings(
        export_dir=export_src,
        defaults_dir=export_src,
        ced_model_path=export_src / "ced_small.onnx",
        clap_model_path=export_src / "clap_audio.onnx",
        classifier_path=export_src / "classifier.json",
        fingerprints_path=fp_copy,
        auto_download_models=False,
    )
    app = create_app(settings)
    with TestClient(app) as tc:
        resp = tc.post(
            "/predict",
            files={"file": ("tone.wav", io.BytesIO(_make_wav_bytes(2.0)), "audio/wav")},
        )
        assert resp.status_code == 200
        body = resp.json()
        _assert_envelope(body, success=True)
        assert body["data"]["decision"] in {"allow", "block"}
        assert json.loads(fp_copy.read_text(encoding="utf-8"))["version"] == 1
