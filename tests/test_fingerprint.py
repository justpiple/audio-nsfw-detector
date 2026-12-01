"""Unit tests for Chromaprint sliding Hamming similarity and FingerprintStore."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.fingerprint import FingerprintStore, compute_fp_similarity, sanitize_entry_name


def test_exact_match_similarity():
    fp = [0x12345678, 0x9ABCDEF0, 0x0F0F0F0F, 0xA5A5A5A5] * 3
    assert compute_fp_similarity(fp, fp) == pytest.approx(1.0)


def test_inverted_bits_similarity_zero():
    a = [0x00000000] * 10
    b = [0xFFFFFFFF] * 10
    assert compute_fp_similarity(a, b) == pytest.approx(0.0)


def test_empty_fingerprint_similarity():
    assert compute_fp_similarity([], [1, 2, 3, 4]) == 0.0
    assert compute_fp_similarity([1, 2, 3, 4], []) == 0.0


def test_short_fingerprint_below_min_overlap_returns_zero():
    short = [558758263, 558758263, 558758263]
    long_ref = [558758263] * 12
    assert compute_fp_similarity(short, long_ref, min_overlap=8) == 0.0


def test_sliding_subsequence_match():
    target = [0x11112222 + i * 0x01010101 for i in range(12)]
    haystack = [0xAAAAAAAA] * 5 + target + [0x55555555] * 6
    assert compute_fp_similarity(target, haystack) == pytest.approx(1.0)


def test_real_fingerprints_json_matches_and_non_matches():
    fp_path = Path("export/fingerprints.json")
    if not fp_path.exists():
        pytest.skip("export/fingerprints.json not present")

    items = {item["name"]: item["fingerprint"] for item in json.loads(fp_path.read_text())["items"]}
    sim_pair_a = compute_fp_similarity(
        items["seed_pair_a_1"],
        items["seed_pair_a_2"],
    )
    assert sim_pair_a >= 0.99

    sim_pair_b = compute_fp_similarity(
        items["seed_pair_b_1"],
        items["seed_pair_b_2"],
    )
    assert sim_pair_b >= 0.95

    sim_unrelated = compute_fp_similarity(
        items["seed_sample_01"],
        items["seed_sample_02"],
    )
    assert sim_unrelated < 0.75


def test_fingerprint_store_atomic_add_and_reload(tmp_path: Path):
    fp_file = tmp_path / "fingerprints.json"
    fp_file.write_text(json.dumps({"version": 1, "items": []}), encoding="utf-8")

    store = FingerprintStore(fp_file)
    assert store.count() == 0

    sample_fp = [100 + i for i in range(10)]
    total = store.add_and_persist("test_clip.wav", duration=2.5, fingerprint=sample_fp)
    assert total == 1
    assert store.count() == 1

    matched_name, sim = store.match(sample_fp, threshold=0.85)
    assert matched_name == "test_clip.wav"
    assert sim == pytest.approx(1.0)

    # Reload from disk to verify atomic persistence
    reloaded = FingerprintStore(fp_file)
    assert reloaded.count() == 1
    assert reloaded.match(sample_fp, threshold=0.85)[0] == "test_clip.wav"


def test_fingerprint_store_dedup_list_and_remove(tmp_path: Path):
    fp_file = tmp_path / "fingerprints.json"
    fp_file.write_text(json.dumps({"version": 1, "items": []}), encoding="utf-8")

    store = FingerprintStore(fp_file)
    fp1 = [100 + i for i in range(10)]
    fp2 = [900 + i for i in range(12)]

    total, added, stored_name = store.add_unique_and_persist(
        "clip_a.wav", duration=2.0, fingerprint=fp1
    )
    assert (total, added, stored_name) == (1, True, "clip_a.wav")

    # Identical fingerprint with a different name should be skipped as duplicate
    total_dup, added_dup, stored_dup = store.add_unique_and_persist(
        "clip_a_copy.wav", duration=2.0, fingerprint=fp1
    )
    assert (total_dup, added_dup, stored_dup) == (1, False, "clip_a.wav")

    # Second distinct clip
    total2, added2, stored2 = store.add_unique_and_persist(
        "clip_b.wav", duration=3.5, fingerprint=fp2
    )
    assert (total2, added2, stored2) == (2, True, "clip_b.wav")

    assert sanitize_entry_name("../../evil?clip#1.wav") == "evil_clip_1.wav"
    assert sanitize_entry_name("   ") == "unnamed"

    entries = store.list_entries()
    assert [e["name"] for e in entries] == ["clip_a.wav", "clip_b.wav"]
    assert entries[1]["fingerprint_length"] == 12

    removed, remaining = store.remove_and_persist("clip_a.wav")
    assert (removed, remaining) == (True, 1)
    assert store.remove_and_persist("does_not_exist.wav") == (False, 1)

    reloaded = FingerprintStore(fp_file)
    assert [e["name"] for e in reloaded.list_entries()] == ["clip_b.wav"]
