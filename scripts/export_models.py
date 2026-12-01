#!/usr/bin/env python3
"""Export CED-Small and CLAP Audio encoders from HuggingFace to ONNX Runtime format.

Alternatively downloads pre-exported *.onnx files when `--ced-url` and `--clap-url`
(or `CED_MODEL_URL` / `CLAP_MODEL_URL` env vars) are provided, with SHA-256 verification.

Requirements for HuggingFace ONNX export (not needed in production container):
    pip install torch transformers onnx onnxruntime
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.bootstrap import download_file_atomic  # noqa: E402
from app.config import (  # noqa: E402
    DEFAULT_CED_MODEL_SHA256,
    DEFAULT_CLAP_MODEL_SHA256,
)

PINNED_CED_REVISION = "06bb40c5ec089e96867ebc5246be02441f4a71e4"
PINNED_CLAP_REVISION = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"


def _export_onnx(
    model: Any,
    dummy_input: Any,
    out_path: Path,
    input_name: str,
    dynamic_axes: dict[str, dict[int, str]],
) -> None:
    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "input_names": [input_name],
        "output_names": ["embedding"],
        "opset_version": 17,
        "do_constant_folding": True,
        "dynamic_axes": dynamic_axes,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model, (dummy_input,), str(out_path), **kwargs)


def export_ced_from_hf(out_path: Path, revision: str = PINNED_CED_REVISION) -> None:
    """Export ``mispeech/ced-small`` 384-d pre-classification embeddings to ONNX."""
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    print(f"[ced_small] Loading mispeech/ced-small@{revision[:8]} from HuggingFace...")
    fe = AutoFeatureExtractor.from_pretrained(
        "mispeech/ced-small",
        revision=revision,
        trust_remote_code=True,
    )
    base = AutoModelForAudioClassification.from_pretrained(
        "mispeech/ced-small",
        revision=revision,
        trust_remote_code=True,
    ).eval()

    class CEDEmbedder(nn.Module):
        def __init__(self, base_model: nn.Module) -> None:
            super().__init__()
            self.base_model = base_model
            self._emb: torch.Tensor | None = None
            last_linear = [m for m in self.base_model.modules() if isinstance(m, nn.Linear)][-1]
            last_linear.register_forward_hook(self._hook)

        def _hook(self, _mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            self._emb = inp[0]

        def forward(self, input_values: torch.Tensor) -> torch.Tensor:
            self._emb = None
            _ = self.base_model(input_values=input_values)
            emb = self._emb
            assert emb is not None
            if emb.ndim == 3:
                emb = torch.cat([emb.mean(dim=1), emb.max(dim=1).values], dim=-1)
            return emb

    embedder = CEDEmbedder(base).eval()
    dummy_wav = np.zeros(16000 * 2, dtype=np.float32)
    dummy_in = fe(dummy_wav, sampling_rate=16000, return_tensors="pt")["input_values"]
    time_axis = int(np.argmax(dummy_in.shape[1:])) + 1

    _export_onnx(
        embedder,
        dummy_in,
        out_path,
        input_name="input_values",
        dynamic_axes={"input_values": {0: "batch", time_axis: "time"}, "embedding": {0: "batch"}},
    )

    with torch.no_grad():
        ref = embedder(dummy_in).numpy()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input_values": dummy_in.numpy()})[0]
    diff = float(np.max(np.abs(ref - got)))
    print(
        f"[ced_small] Saved {out_path} ({out_path.stat().st_size / (1024 * 1024):.1f} MB, max_diff={diff:.2e})"
    )


def export_clap_from_hf(out_path: Path, revision: str = PINNED_CLAP_REVISION) -> None:
    """Export ``laion/clap-htsat-unfused`` 512-d projected audio embeddings to ONNX."""
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    from transformers import ClapModel, ClapProcessor

    print(f"[clap_audio] Loading laion/clap-htsat-unfused@{revision[:8]} from HuggingFace...")
    proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused", revision=revision)
    base = ClapModel.from_pretrained("laion/clap-htsat-unfused", revision=revision).eval()

    class CLAPAudioEmbedder(nn.Module):
        def __init__(self, clap_model: nn.Module) -> None:
            super().__init__()
            self.audio_model = clap_model.audio_model
            self.audio_projection = clap_model.audio_projection

        def forward(self, input_features: torch.Tensor) -> torch.Tensor:
            out = self.audio_model(input_features=input_features)
            pooled = out.pooler_output if hasattr(out, "pooler_output") else out[1]
            return self.audio_projection(pooled)

    embedder = CLAPAudioEmbedder(base).eval()
    dummy_wav = np.zeros(48000 * 2, dtype=np.float32)
    dummy_in = proc(audio=dummy_wav, sampling_rate=48000, return_tensors="pt")["input_features"]

    _export_onnx(
        embedder,
        dummy_in,
        out_path,
        input_name="input_features",
        dynamic_axes={"input_features": {0: "batch"}, "embedding": {0: "batch"}},
    )

    with torch.no_grad():
        ref = embedder(dummy_in).numpy()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input_features": dummy_in.numpy()})[0]
    diff = float(np.max(np.abs(ref - got)))
    print(
        f"[clap_audio] Saved {out_path} ({out_path.stat().st_size / (1024 * 1024):.1f} MB, max_diff={diff:.2e})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export or download ONNX encoders into export/.")
    parser.add_argument("--export-dir", type=Path, default=REPO_ROOT / "export")
    parser.add_argument("--ced-url", type=str, default=os.getenv("CED_MODEL_URL", ""))
    parser.add_argument("--clap-url", type=str, default=os.getenv("CLAP_MODEL_URL", ""))
    parser.add_argument(
        "--ced-sha256",
        type=str,
        default=os.getenv("CED_MODEL_SHA256", DEFAULT_CED_MODEL_SHA256),
    )
    parser.add_argument(
        "--clap-sha256",
        type=str,
        default=os.getenv("CLAP_MODEL_SHA256", DEFAULT_CLAP_MODEL_SHA256),
    )
    parser.add_argument("--ced-revision", type=str, default=PINNED_CED_REVISION)
    parser.add_argument("--clap-revision", type=str, default=PINNED_CLAP_REVISION)
    parser.add_argument("--force", action="store_true", help="Overwrite existing .onnx files")
    args = parser.parse_args()

    args.export_dir.mkdir(parents=True, exist_ok=True)
    ced_path = args.export_dir / "ced_small.onnx"
    clap_path = args.export_dir / "clap_audio.onnx"

    if ced_path.exists() and not args.force:
        print(f"[skip] {ced_path} already exists")
    elif args.ced_url:
        download_file_atomic(args.ced_url, ced_path, expected_sha256=args.ced_sha256 or None)
    else:
        export_ced_from_hf(ced_path, revision=args.ced_revision)

    if clap_path.exists() and not args.force:
        print(f"[skip] {clap_path} already exists")
    elif args.clap_url:
        download_file_atomic(args.clap_url, clap_path, expected_sha256=args.clap_sha256 or None)
    else:
        export_clap_from_hf(clap_path, revision=args.clap_revision)

    if not ced_path.exists() or not clap_path.exists():
        print("Export failed: expected ONNX files are missing.", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
