#!/usr/bin/env python3
"""Verify numerical parity between app.audio pure-NumPy DSP and HuggingFace preprocessors.

Requires dev/training dependencies (`torch`, `torchaudio`, `transformers`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.audio import (  # noqa: E402
    CLAP_SAMPLE_RATE,
    extract_ced_features,
    extract_clap_features,
    resample_48k_to_16k,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify NumPy DSP vs HuggingFace feature extractors."
    )
    parser.add_argument(
        "--tol", type=float, default=1e-4, help="Maximum allowed absolute difference"
    )
    args = parser.parse_args()

    from transformers import AutoFeatureExtractor, ClapProcessor

    ced_fe = AutoFeatureExtractor.from_pretrained("mispeech/ced-small", trust_remote_code=True)
    clap_proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")

    rng = np.random.default_rng(42)
    for seconds in (1.5, 5.0, 10.0):
        wav_48k = (0.25 * rng.standard_normal(int(CLAP_SAMPLE_RATE * seconds))).astype(np.float32)
        wav_16k = resample_48k_to_16k(wav_48k)

        np_ced = extract_ced_features(wav_16k)
        hf_ced = ced_fe(wav_16k, sampling_rate=16000, return_tensors="pt")["input_values"].numpy()
        ced_diff = float(np.max(np.abs(np_ced - hf_ced)))

        np_clap = extract_clap_features(wav_48k)
        hf_clap = clap_proc(audio=wav_48k, sampling_rate=48000, return_tensors="np")[
            "input_features"
        ]
        clap_diff = float(np.max(np.abs(np_clap - hf_clap)))

        print(
            f"seconds={seconds:4.1f} | ced_max_diff={ced_diff:.3e} | clap_max_diff={clap_diff:.3e}"
        )
        assert ced_diff <= args.tol, f"CED parity drift exceeded tol: {ced_diff}"
        assert clap_diff <= args.tol, f"CLAP parity drift exceeded tol: {clap_diff}"

    print("Parity verification PASSED.")


if __name__ == "__main__":
    main()
