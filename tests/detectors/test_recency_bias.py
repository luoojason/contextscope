"""Unit tests for recency_bias detector."""

from __future__ import annotations

import math

from contextscope.config import Thresholds
from contextscope.detectors._segments import compute_segments
from contextscope.detectors.recency_bias import (
    score_recency_bias_attention,
    score_recency_bias_logprobs,
    score_recency_bias_perturbation,
)


def _uniform_mass(n: int) -> list[float]:
    return [1.0 / n] * n


def _recent_heavy_mass(n: int, recent_fraction: float = 0.5) -> list[float]:
    """Put `recent_fraction` of total mass in the last 10% of tokens."""
    mass = [0.0] * n
    recent_start = int(n * 0.9)
    recent_n = n - recent_start
    early_n = recent_start

    if recent_n == 0 or early_n == 0:
        return _uniform_mass(n)

    per_recent = recent_fraction / recent_n
    per_early = (1.0 - recent_fraction) / early_n
    for i in range(n):
        mass[i] = per_recent if i >= recent_start else per_early
    return mass


# ---------------------------------------------------------------------------
# Attention-based
# ---------------------------------------------------------------------------


def test_uniform_mass_gives_low_score():
    segs = compute_segments(100, system_len=0)
    score, _ = score_recency_bias_attention(_uniform_mass(100), segs)
    assert score < 0.15


def test_recency_heavy_mass_gives_high_score():
    segs = compute_segments(100, system_len=0)
    mass = _recent_heavy_mass(100, recent_fraction=0.8)
    score, _ = score_recency_bias_attention(mass, segs)
    assert score > 0.5


def test_zero_total_mass_returns_zero():
    segs = compute_segments(100)
    score, warnings = score_recency_bias_attention([0.0] * 100, segs)
    assert score == 0.0
    assert warnings == []


def test_warning_emitted_on_high_score():
    thresholds = Thresholds(recency_bias_warn=0.3, recency_bias_high=0.6)
    segs = compute_segments(100, system_len=0)
    mass = _recent_heavy_mass(100, recent_fraction=0.9)
    score, warnings = score_recency_bias_attention(mass, segs, thresholds)
    assert any(w.code == "RECENCY_BIAS" for w in warnings)


def test_score_clamped_to_zero_one():
    segs = compute_segments(100, system_len=0)
    mass = _recent_heavy_mass(100, recent_fraction=0.99)
    score, _ = score_recency_bias_attention(mass, segs)
    assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# Perturbation-based
# ---------------------------------------------------------------------------


def test_identical_texts_give_zero_perturbation_score():
    score, _ = score_recency_bias_perturbation("Paris is the capital.", "Paris is the capital.")
    assert score < 0.1


def test_very_different_texts_give_high_perturbation_score():
    score, _ = score_recency_bias_perturbation("A" * 100, "Z" * 100)
    assert score > 0.8


# ---------------------------------------------------------------------------
# Logprobs-based
# ---------------------------------------------------------------------------


def test_empty_entropy_returns_zero():
    score, warnings = score_recency_bias_logprobs([])
    assert score == 0.0
    assert warnings == []


def test_uniform_entropy_gives_low_score():
    entropies = [0.5] * 20
    score, _ = score_recency_bias_logprobs(entropies)
    assert score < 0.1


def test_high_early_entropy_gives_positive_score():
    # First half high entropy, second half low entropy → recency bias signal
    entropies = [math.log(5)] * 10 + [0.01] * 10
    score, _ = score_recency_bias_logprobs(entropies)
    assert score > 0.3


def test_logprobs_warning_is_info_only():
    entropies = [math.log(5)] * 10 + [0.01] * 10
    _, warnings = score_recency_bias_logprobs(entropies)
    for w in warnings:
        assert w.severity == "info"
