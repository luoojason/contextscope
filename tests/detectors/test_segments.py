"""Unit tests for segment boundary computation."""

from __future__ import annotations

import pytest

from contextscope.detectors._segments import compute_segments


def test_basic_no_system():
    segs = compute_segments(100, system_len=0)
    assert segs.system is None
    assert segs.total_len == 100
    # early + middle + recent covers all 100 tokens
    e_start, e_end = segs.early
    m_start, m_end = segs.middle
    r_start, r_end = segs.recent
    assert e_start == 0
    assert r_end == 100
    assert e_end == m_start
    assert m_end == r_start


def test_with_system():
    segs = compute_segments(100, system_len=10)
    assert segs.system == (0, 10)
    e_start, _ = segs.early
    assert e_start == 10  # non-system starts at 10


def test_total_coverage():
    segs = compute_segments(50, system_len=5)
    all_positions = set()
    if segs.system:
        s, e = segs.system
        all_positions.update(range(s, e))
    s, e = segs.early
    all_positions.update(range(s, e))
    s, e = segs.middle
    all_positions.update(range(s, e))
    s, e = segs.recent
    all_positions.update(range(s, e))
    assert all_positions == set(range(50))


def test_early_and_recent_at_least_one():
    segs = compute_segments(5, system_len=0)
    _, e_end = segs.early
    r_start, _ = segs.recent
    assert e_end > 0
    assert r_start >= 0


def test_invalid_total_len():
    with pytest.raises(ValueError):
        compute_segments(0)


def test_system_len_exceeding_total_clamped():
    # system_len >= total_len should be clamped to 0
    segs = compute_segments(10, system_len=15)
    assert segs.system is None


def test_segments_is_frozen():
    segs = compute_segments(100)
    with pytest.raises((AttributeError, TypeError)):
        segs.total_len = 999  # type: ignore[misc]


@pytest.mark.parametrize("total,system", [
    (10, 0),
    (100, 10),
    (1000, 200),
    (20, 5),
])
def test_parametric_coverage(total, system):
    segs = compute_segments(total, system_len=system)
    covered = 0
    if segs.system:
        s, e = segs.system
        covered += e - s
    for seg in [segs.early, segs.middle, segs.recent]:
        s, e = seg
        covered += e - s
    assert covered == total
