"""Tests for Diagnostics and Warning dataclasses."""

from __future__ import annotations

import pytest

from contextscope.diagnostics import Diagnostics, Result, Warning


def _make_diagnostics(**overrides):
    defaults = dict(
        lost_system_prompt=None,
        recency_bias=0.1,
        ignored_early_context=0.2,
        attention_by_segment=None,
        output_entropy=None,
        warnings=[],
        provider="huggingface",
        method="attention",
        context_token_count=100,
        model_name="test-model",
    )
    defaults.update(overrides)
    return Diagnostics(**defaults)


def test_diagnostics_is_frozen():
    d = _make_diagnostics()
    with pytest.raises((AttributeError, TypeError)):
        d.recency_bias = 0.9  # type: ignore[misc]


def test_warning_is_frozen():
    w = Warning(
        code="RECENCY_BIAS",
        severity="warn",
        message="test",
        evidence={"score": 0.6},
    )
    with pytest.raises((AttributeError, TypeError)):
        w.severity = "high"  # type: ignore[misc]


def test_diagnostics_scores_in_range():
    d = _make_diagnostics(recency_bias=0.5, ignored_early_context=0.7)
    assert 0.0 <= d.recency_bias <= 1.0
    assert 0.0 <= d.ignored_early_context <= 1.0


def test_diagnostics_lost_system_prompt_can_be_none():
    d = _make_diagnostics(lost_system_prompt=None)
    assert d.lost_system_prompt is None


def test_diagnostics_attention_by_segment_structure():
    seg = {"system": 0.05, "early": 0.10, "middle": 0.40, "recent": 0.45}
    d = _make_diagnostics(attention_by_segment=seg)
    assert abs(sum(d.attention_by_segment.values()) - 1.0) < 0.01


def test_warning_evidence_is_dict():
    w = Warning(code="LOST_SYSTEM_PROMPT", severity="high", message="m", evidence={"x": 0.1})
    assert isinstance(w.evidence, dict)


def test_result_has_text_and_diagnostics():
    d = _make_diagnostics()
    r = Result(text="hello", diagnostics=d)
    assert r.text == "hello"
    assert r.diagnostics is d
