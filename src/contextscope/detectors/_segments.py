from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Segments:
    """Token index ranges for context segments.

    All indices are in token space; end is exclusive.
    """

    system: tuple[int, int] | None  # (start, end) or None if no system prompt
    early: tuple[int, int]          # first ~10% of non-system tokens
    middle: tuple[int, int]
    recent: tuple[int, int]         # last ~10% of non-system tokens
    total_len: int


def compute_segments(total_len: int, system_len: int = 0) -> Segments:
    """Compute segment boundaries given total token count and system token length.

    Args:
        total_len: Total number of input tokens.
        system_len: Number of tokens belonging to the system prompt (0 if none).

    Returns:
        Segments with pre-computed start/end pairs.
    """
    if total_len <= 0:
        raise ValueError(f"total_len must be > 0, got {total_len}")
    if system_len < 0 or system_len >= total_len:
        system_len = 0

    non_system_len = total_len - system_len
    # Guarantee at least 1 token per boundary segment
    early_len = max(1, int(non_system_len * 0.10))
    recent_len = max(1, int(non_system_len * 0.10))

    # Middle absorbs remainder; clamp to at least 0
    middle_len = max(0, non_system_len - early_len - recent_len)

    start = system_len
    early_end = start + early_len
    middle_end = early_end + middle_len
    recent_end = middle_end + recent_len

    # Clamp recent_end to total_len (rounding may overshoot by 1)
    recent_end = min(recent_end, total_len)

    return Segments(
        system=(0, system_len) if system_len > 0 else None,
        early=(start, early_end),
        middle=(early_end, middle_end),
        recent=(middle_end, recent_end),
        total_len=total_len,
    )
