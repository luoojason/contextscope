"""Unit tests for ignored_early_context detector."""

from __future__ import annotations

import math

from contextscope.config import Thresholds
from contextscope.detectors._segments import compute_segments
from contextscope.detectors.ignored_early_context import (
    score_ignored_early_attention,
    score_ignored_early_logprobs,
    score_ignored_early_perturbation,
)


def _uniform_mass(n: int) -> list[float]:
    return [1.0 / n] * n


def _early_starved_mass(n: int, early_share: float = 0.001) -> list[float]:
    """Put almost no mass in the early segment."""
    mass = [0.0] * n
    early_end = max(1, int(n * 0.10))
    rest_n = n - early_end
    if rest_n == 0:
        return _uniform_mass(n)
    per_early = early_share / early_end
    per_rest = (1.0 - early_share) / rest_n
    for i in range(n):
        mass[i] = per_early if i < early_end else per_rest
    return mass


# ---------------------------------------------------------------------------
# Attention-based
# ---------------------------------------------------------------------------


def test_uniform_mass_gives_zero_score():
    segs = compute_segments(100, system_len=0)
    score, _ = score_ignored_early_attention(_uniform_mass(100), segs)
    assert score < 0.15


def test_early_starved_mass_gives_high_score():
    segs = compute_segments(100, system_len=0)
    mass = _early_starved_mass(100, early_share=0.001)
    score, _ = score_ignored_early_attention(mass, segs)
    assert score > 0.8


def test_zero_total_mass_returns_zero():
    segs = compute_segments(100)
    score, _ = score_ignored_early_attention([0.0] * 100, segs)
    assert score == 0.0


def test_warning_emitted_on_high_score():
    thresholds = Thresholds(ignored_early_warn=0.3, ignored_early_high=0.5)
    segs = compute_segments(100, system_len=0)
    mass = _early_starved_mass(100)
    score, warnings = score_ignored_early_attention(mass, segs, thresholds)
    assert any(w.code == "IGNORED_EARLY_CONTEXT" for w in warnings)


def test_score_in_zero_one():
    segs = compute_segments(100, system_len=0)
    mass = _early_starved_mass(100)
    score, _ = score_ignored_early_attention(mass, segs)
    assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# Perturbation-based
# ---------------------------------------------------------------------------


def test_identical_outputs_give_high_score():
    score, _ = score_ignored_early_perturbation("same output", "same output")
    assert score > 0.9


def test_very_different_outputs_give_low_score():
    score, _ = score_ignored_early_perturbation("A" * 100, "Z" * 100)
    assert score < 0.2


# ---------------------------------------------------------------------------
# Logprobs-based
# ---------------------------------------------------------------------------


def test_empty_entropy_returns_zero():
    score, _ = score_ignored_early_logprobs([])
    assert score == 0.0


def test_uniform_entropy_gives_low_score():
    score, _ = score_ignored_early_logprobs([0.5] * 20)
    assert score < 0.1


def test_high_late_entropy_gives_positive_score():
    # Second half higher entropy → model less certain later → possible ignored early context
    entropies = [0.01] * 10 + [math.log(5)] * 10
    score, _ = score_ignored_early_logprobs(entropies)
    assert score > 0.3


def test_logprobs_warning_is_info_only():
    entropies = [0.01] * 10 + [math.log(5)] * 10
    _, warnings = score_ignored_early_logprobs(entropies)
    for w in warnings:
        assert w.severity == "info"
