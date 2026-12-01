"""Shared sliding-window indexing helpers used by both training and inference."""

from __future__ import annotations


def compute_window_starts(
    total_len: int,
    window_len: int,
    stride: int,
    min_tail_delta: int = 0,
) -> list[int]:
    """Compute sliding window start indices covering [0, total_len) without duplicate tail passes.

    Args:
        total_len: Total sequence length (samples or spectrogram frames).
        window_len: Fixed model window length.
        stride: Step size between consecutive windows (must be >= 1).
        min_tail_delta: Minimum remaining advance required before appending/shifting a tail window.
    """
    if window_len <= 0:
        raise ValueError("window_len must be > 0")
    if stride <= 0:
        raise ValueError("stride must be > 0")
    if total_len <= window_len:
        return [0]

    last_start = total_len - window_len
    starts = list(range(0, last_start + 1, stride))
    gap = last_start - starts[-1]
    if gap <= 0:
        return starts

    if len(starts) == 1:
        if gap >= min_tail_delta:
            starts.append(last_start)
        return starts

    if gap < min_tail_delta and (last_start - starts[-2]) <= window_len:
        starts[-1] = last_start
    else:
        starts.append(last_start)
    return starts
