"""Layer 1 Chromaprint acoustic fingerprinting and thread-safe atomic storage."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

MIN_FP_OVERLAP = 8

# Fast 256-entry popcount lookup table for 32-bit XOR Hamming distance
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_entry_name(raw_name: str | None, fallback: str = "unnamed") -> str:
    """Normalize a blacklist entry name so it is safe for URL path routing and JSON keys."""
    candidate = (raw_name or "").strip()
    if not candidate:
        return fallback
    cleaned = _UNSAFE_NAME_CHARS.sub("_", candidate).strip("._")
    return cleaned[:128] or fallback


def compute_fp_similarity(
    query: Sequence[int] | np.ndarray,
    ref: Sequence[int] | np.ndarray,
    min_overlap: int = MIN_FP_OVERLAP,
) -> float:
    """Compute maximum sliding 32-bit bitwise Hamming similarity in [0.0, 1.0].

    Requires at least `min_overlap` overlapping 32-bit subfingerprints (~1s of
    non-stationary audio) to guard against short or constant-tone false positives.
    """
    a = np.asarray(query, dtype=np.uint32).reshape(-1)
    b = np.asarray(ref, dtype=np.uint32).reshape(-1)
    if a.size < min_overlap or b.size < min_overlap:
        return 0.0

    if a.size > b.size:
        a, b = b, a

    m = int(a.size)
    n = int(b.size)
    best_sim = 0.0

    for shift in range(-(m - min_overlap), n - min_overlap + 1):
        a_start = max(0, -shift)
        b_start = max(0, shift)
        overlap = min(m - a_start, n - b_start)
        if overlap < min_overlap:
            continue

        xor = a[a_start : a_start + overlap] ^ b[b_start : b_start + overlap]
        bit_errors = int(_POPCOUNT_LUT[xor.view(np.uint8)].sum())
        sim = 1.0 - (bit_errors / (32.0 * overlap))
        if sim > best_sim:
            best_sim = sim
            if best_sim >= 1.0:
                return 1.0

    return float(best_sim)


def extract_fpcalc(audio_path: Path, length_seconds: int = 15) -> tuple[float, list[int]]:
    """Run `fpcalc -raw -json -length <length_seconds>` and return (duration, fingerprint)."""
    try:
        proc = subprocess.run(
            ["fpcalc", "-raw", "-json", "-length", str(length_seconds), str(audio_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except FileNotFoundError:
        logger.warning("fpcalc binary not found on PATH; skipping Layer 1 fingerprinting")
        return 0.0, []
    except OSError as exc:
        logger.warning("Failed to execute fpcalc", extra={"error": str(exc)})
        return 0.0, []
    except subprocess.TimeoutExpired:
        logger.warning("fpcalc timed out", extra={"audio_path": str(audio_path)})
        return 0.0, []

    if proc.returncode != 0:
        logger.warning(
            "fpcalc exited non-zero",
            extra={"returncode": proc.returncode, "stderr": proc.stderr.strip()},
        )
        return 0.0, []

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse fpcalc JSON output", extra={"error": str(exc)})
        return 0.0, []

    duration = float(payload.get("duration", 0.0))
    raw_fp = payload.get("fingerprint", [])
    fp = [int(x) & 0xFFFFFFFF for x in raw_fp]
    return duration, fp


class FingerprintStore:
    """Thread-safe in-memory index and atomic JSON store for Chromaprint fingerprints."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._version = 1
        self._items: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            logger.warning(
                "Fingerprints file not found, starting empty",
                extra={"path": str(self._path)},
            )
            return
        with self._path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        self._version = int(data.get("version", 1))
        items = data.get("items", [])
        self._items = [
            {
                "name": str(item["name"]),
                "duration": float(item.get("duration", 0.0)),
                "fingerprint": [int(x) & 0xFFFFFFFF for x in item.get("fingerprint", [])],
            }
            for item in items
        ]

    def count(self) -> int:
        with self._lock:
            return len(self._items)

    def list_entries(self) -> list[dict[str, Any]]:
        """Return lightweight metadata for all blacklisted fingerprints."""
        with self._lock:
            return [
                {
                    "name": item["name"],
                    "duration": round(float(item["duration"]), 2),
                    "fingerprint_length": len(item["fingerprint"]),
                }
                for item in self._items
            ]

    def match(self, query_fp: Sequence[int], threshold: float) -> tuple[str | None, float]:
        """Find best matching fingerprint. Returns (matched_name_or_None, best_similarity)."""
        if not query_fp:
            return None, 0.0

        with self._lock:
            snapshot = list(self._items)

        best_name: str | None = None
        best_sim = 0.0
        for item in snapshot:
            sim = compute_fp_similarity(query_fp, item["fingerprint"])
            if sim > best_sim:
                best_sim = sim
                best_name = item["name"]

        if best_sim >= threshold:
            return best_name, round(best_sim, 6)
        return None, round(best_sim, 6)

    def add_unique_and_persist(
        self,
        name: str,
        duration: float,
        fingerprint: Sequence[int],
        upsert_by_name: bool = True,
    ) -> tuple[int, bool, str]:
        """Insert or update a fingerprint atomically, skipping exact fingerprint duplicates.

        Returns (total_fingerprints, added_or_updated, stored_name).
        """
        fp_norm = [int(x) & 0xFFFFFFFF for x in fingerprint]
        entry = {
            "name": name,
            "duration": round(float(duration), 2),
            "fingerprint": fp_norm,
        }
        with self._lock:
            for existing in self._items:
                if existing["fingerprint"] == fp_norm:
                    return len(self._items), False, str(existing["name"])

            prev_items = list(self._items)
            if upsert_by_name:
                self._items = [it for it in self._items if it["name"] != name]
            self._items.append(entry)
            payload = {"version": self._version, "items": self._items}
            try:
                self._write_atomic(payload)
            except Exception:
                self._items = prev_items
                raise
            return len(self._items), True, name

    def add_and_persist(self, name: str, duration: float, fingerprint: Sequence[int]) -> int:
        """Append or upsert a fingerprint under lock and persist atomically to disk."""
        total, _, _ = self.add_unique_and_persist(
            name=name,
            duration=duration,
            fingerprint=fingerprint,
            upsert_by_name=True,
        )
        return total

    def remove_and_persist(self, name: str) -> tuple[bool, int]:
        """Remove entries matching `name` under lock and persist atomically.

        Returns (removed, total_remaining).
        """
        with self._lock:
            prev_items = list(self._items)
            remaining = [it for it in self._items if it["name"] != name]
            if len(remaining) == len(prev_items):
                return False, len(prev_items)
            self._items = remaining
            payload = {"version": self._version, "items": self._items}
            try:
                self._write_atomic(payload)
            except Exception:
                self._items = prev_items
                raise
            return True, len(self._items)

    def _write_atomic(self, payload: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".fingerprints.",
            suffix=".tmp",
            dir=str(self._path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self._path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
