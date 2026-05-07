"""Tests for wrap() dispatch logic."""

from __future__ import annotations

import pytest

from contextscope.core import _is_anthropic_client, _is_hf_model, _is_openai_client
from contextscope.exceptions import AttentionUnavailableError


class _FakeHFModel:
    class config:
        _attn_implementation = "eager"
        name_or_path = "fake"


class _FakeTokenizer:
    pass


class _FakeOpenAI:
    class chat:
        class completions:
            pass


class _FakeAnthropic:
    class messages:
        @staticmethod
        def create(**kwargs):
            pass


class _FakeSDPAModel:
    class config:
        _attn_implementation = "sdpa"


# ---------------------------------------------------------------------------
# Predicate tests
# ---------------------------------------------------------------------------


def test_is_hf_model_with_model_and_tokenizer():
    assert _is_hf_model(_FakeHFModel(), _FakeTokenizer())


def test_is_hf_model_no_tokenizer():
    assert not _is_hf_model(_FakeHFModel(), None)


def test_is_hf_model_no_config():
    assert not _is_hf_model(object(), _FakeTokenizer())


def test_is_openai_client():
    assert _is_openai_client(_FakeOpenAI())


def test_is_not_openai_client_for_anthropic():
    assert not _is_openai_client(_FakeAnthropic())


def test_is_anthropic_client():
    assert _is_anthropic_client(_FakeAnthropic())


def test_is_not_anthropic_client_for_openai():
    assert not _is_anthropic_client(_FakeOpenAI())


# ---------------------------------------------------------------------------
# wrap() dispatch
# ---------------------------------------------------------------------------


def test_wrap_hf_returns_hf_adapter():
    import contextscope
    from contextscope.adapters.huggingface import HFAdapter

    adapter = contextscope.wrap(_FakeHFModel(), tokenizer=_FakeTokenizer())
    assert isinstance(adapter, HFAdapter)


def test_wrap_openai_returns_openai_adapter():
    import contextscope
    from contextscope.adapters.openai import OpenAIAdapter

    adapter = contextscope.wrap(_FakeOpenAI())
    assert isinstance(adapter, OpenAIAdapter)


def test_wrap_anthropic_returns_anthropic_adapter():
    import contextscope
    from contextscope.adapters.anthropic import AnthropicAdapter

    adapter = contextscope.wrap(_FakeAnthropic())
    assert isinstance(adapter, AnthropicAdapter)


def test_wrap_anthropic_perturbation_probe_flag():
    import contextscope
    from contextscope.adapters.anthropic import AnthropicAdapter

    adapter = contextscope.wrap(_FakeAnthropic(), perturbation_probe=True)
    assert isinstance(adapter, AnthropicAdapter)
    assert adapter._perturbation_probe is True


def test_wrap_unknown_type_raises():
    import contextscope

    with pytest.raises(ValueError, match="Cannot recognize target type"):
        contextscope.wrap("not-a-client")


def test_wrap_sdpa_model_raises_attention_unavailable():
    import contextscope

    with pytest.raises(AttentionUnavailableError, match="eager"):
        contextscope.wrap(_FakeSDPAModel(), tokenizer=_FakeTokenizer())


def test_wrap_no_extras_imports_work():
    """wrap and core types must import without any optional dep."""
    import contextscope

    assert callable(contextscope.wrap)
    assert contextscope.Diagnostics is not None
    assert contextscope.Warning is not None
