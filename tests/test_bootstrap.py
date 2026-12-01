"""Unit tests for startup artifact seeding and atomic SHA-256 model downloads."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import pytest

from app.bootstrap import download_file_atomic, ensure_artifacts
from app.config import Settings


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def test_ensure_artifacts_seeds_defaults_and_downloads_missing_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    defaults_dir = tmp_path / "defaults"
    defaults_dir.mkdir()
    (defaults_dir / "classifier.json").write_text('{"version": 2}', encoding="utf-8")
    (defaults_dir / "fingerprints.json").write_text('{"version": 1, "items": []}', encoding="utf-8")

    ced_bytes = b"ced-onnx-binary-payload"
    clap_bytes = b"clap-onnx-binary-payload"
    ced_sha = hashlib.sha256(ced_bytes).hexdigest()
    clap_sha = hashlib.sha256(clap_bytes).hexdigest()

    def _fake_urlopen(req: Any, timeout: float = 180.0) -> _FakeResponse:
        url = req.full_url
        if "ced_small" in url:
            return _FakeResponse(ced_bytes)
        if "clap_audio" in url:
            return _FakeResponse(clap_bytes)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("app.bootstrap.urllib.request.urlopen", _fake_urlopen)

    export_dir = tmp_path / "export"
    data_dir = tmp_path / "data"
    settings = Settings(
        export_dir=export_dir,
        defaults_dir=defaults_dir,
        fingerprints_path=data_dir / "fingerprints.json",
        ced_model_url="https://example.com/ced_small.onnx",
        clap_model_url="https://example.com/clap_audio.onnx",
        ced_model_sha256=ced_sha,
        clap_model_sha256=clap_sha,
        auto_download_models=True,
    )

    ensure_artifacts(settings)
    assert (export_dir / "classifier.json").read_text(encoding="utf-8") == '{"version": 2}'
    assert (data_dir / "fingerprints.json").exists()
    assert (export_dir / "ced_small.onnx").read_bytes() == ced_bytes
    assert (export_dir / "clap_audio.onnx").read_bytes() == clap_bytes


def test_download_file_atomic_rejects_sha256_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "app.bootstrap.urllib.request.urlopen",
        lambda req, timeout=180.0: _FakeResponse(b"corrupted-bytes"),
    )
    dest = tmp_path / "ced_small.onnx"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_file_atomic(
            "https://example.com/ced_small.onnx",
            dest,
            expected_sha256="0" * 64,
            max_attempts=1,
        )
    assert not dest.exists()


def test_ensure_artifacts_errors_when_auto_download_disabled(tmp_path: Path):
    defaults_dir = tmp_path / "defaults"
    defaults_dir.mkdir()
    (defaults_dir / "classifier.json").write_text('{"version": 2}', encoding="utf-8")
    (defaults_dir / "fingerprints.json").write_text('{"version": 1, "items": []}', encoding="utf-8")

    settings = Settings(
        export_dir=tmp_path / "export",
        defaults_dir=defaults_dir,
        auto_download_models=False,
    )
    with pytest.raises(FileNotFoundError, match="AUTO_DOWNLOAD_MODELS=false"):
        ensure_artifacts(settings)
