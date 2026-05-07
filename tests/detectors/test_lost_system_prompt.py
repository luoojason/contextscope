"""Unit tests for lost_system_prompt detector."""

from __future__ import annotations

from contextscope.config import Thresholds
from contextscope.detectors._segments import compute_segments
from contextscope.detectors._utils import _edit_distance
from contextscope.detectors._utils import text_similarity as _text_similarity
from contextscope.detectors.lost_system_prompt import (
    score_lost_system_prompt_attention,
    score_lost_system_prompt_perturbation,
)


def _uniform_mass(n: int) -> list[float]:
    return [1.0 / n] * n


def _zero_system_mass(total: int, system_len: int) -> list[float]:
    mass = [1.0 / (total - system_len)] * total
    for i in range(system_len):
        mass[i] = 0.0
    return mass


# ---------------------------------------------------------------------------
# Attention-based detector
# ---------------------------------------------------------------------------


def test_no_system_returns_none():
    segs = compute_segments(total_len=100, system_len=0)
    mass = _uniform_mass(100)
    score, warnings = score_lost_system_prompt_attention(mass, segs)
    assert score is None
    assert warnings == []


def test_uniform_mass_gives_zero_score():
    segs = compute_segments(total_len=100, system_len=10)
    mass = _uniform_mass(100)
    score, warnings = score_lost_system_prompt_attention(mass, segs)
    assert score is not None
    assert score < 0.1
    assert warnings == []


def test_zero_system_mass_gives_max_score():
    total, sys_len = 100, 10
    segs = compute_segments(total_len=total, system_len=sys_len)
    mass = _zero_system_mass(total, sys_len)
    total_m = sum(mass)
    mass = [m / total_m for m in mass]
    score, warnings = score_lost_system_prompt_attention(mass, segs)
    assert score is not None
    assert score > 0.9


def test_high_severity_emitted_above_threshold():
    thresholds = Thresholds(lost_system_prompt_warn=0.3, lost_system_prompt_high=0.5)
    total, sys_len = 100, 10
    segs = compute_segments(total_len=total, system_len=sys_len)
    mass = _zero_system_mass(total, sys_len)
    total_m = sum(mass)
    mass = [m / total_m for m in mass]
    score, warnings = score_lost_system_prompt_attention(mass, segs, thresholds)
    assert any(w.severity == "high" for w in warnings)
    assert any(w.code == "LOST_SYSTEM_PROMPT" for w in warnings)


def test_warn_severity_emitted_in_middle_range():
    thresholds = Thresholds(lost_system_prompt_warn=0.3, lost_system_prompt_high=0.9)
    total, sys_len = 100, 10
    segs = compute_segments(total_len=total, system_len=sys_len)
    # System gets half of uniform share
    mass = [1.0 / total] * total
    for i in range(sys_len):
        mass[i] = 0.5 / total  # half of uniform
    total_m = sum(mass)
    mass = [m / total_m for m in mass]
    score, warnings = score_lost_system_prompt_attention(mass, segs, thresholds)
    assert score is not None
    assert score > 0.0


# ---------------------------------------------------------------------------
# Perturbation-based detector
# ---------------------------------------------------------------------------


def test_identical_texts_give_high_score():
    score, warnings = score_lost_system_prompt_perturbation("Hello world", "Hello world")
    assert score > 0.95


def test_completely_different_texts_give_low_score():
    score, warnings = score_lost_system_prompt_perturbation("AAAA", "ZZZZ")
    assert score < 0.5


def test_perturbation_warning_code():
    score, warnings = score_lost_system_prompt_perturbation(
        "Hello world", "Hello world",
        Thresholds(lost_system_prompt_warn=0.3, lost_system_prompt_high=0.6),
    )
    assert any(w.code == "LOST_SYSTEM_PROMPT" for w in warnings)


# ---------------------------------------------------------------------------
# Edit distance helpers
# ---------------------------------------------------------------------------


def test_edit_distance_identical():
    assert _edit_distance("abc", "abc") == 0


def test_edit_distance_empty():
    assert _edit_distance("", "abc") == 3
    assert _edit_distance("abc", "") == 3


def test_edit_distance_one_sub():
    assert _edit_distance("abc", "axc") == 1


def test_text_similarity_identical():
    assert _text_similarity("hello", "hello") > 0.99


def test_text_similarity_empty():
    assert _text_similarity("", "") == 1.0
    assert _text_similarity("abc", "") == 0.0
