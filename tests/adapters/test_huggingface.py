"""Tests for HFAdapter using a tiny offline GPT2 model."""

from __future__ import annotations

import pytest

from contextscope.diagnostics import Diagnostics, Result
from contextscope.exceptions import AttentionUnavailableError


def test_hf_adapter_raises_on_sdpa_model(sdpa_model, fake_tokenizer):
    import contextscope

    with pytest.raises(AttentionUnavailableError, match="eager"):
        contextscope.wrap(sdpa_model, tokenizer=fake_tokenizer)


def test_hf_adapter_raises_with_message_about_reload(sdpa_model, fake_tokenizer):
    import contextscope

    with pytest.raises(AttentionUnavailableError, match="attn_implementation"):
        contextscope.wrap(sdpa_model, tokenizer=fake_tokenizer)


def test_hf_adapter_accepts_eager_model(tiny_gpt2_model, fake_tokenizer):
    import contextscope
    from contextscope.adapters.huggingface import HFAdapter

    adapter = contextscope.wrap(tiny_gpt2_model, tokenizer=fake_tokenizer)
    assert isinstance(adapter, HFAdapter)


def test_hf_adapter_generate_returns_result(tiny_gpt2_model, fake_tokenizer):
    import contextscope

    adapter = contextscope.wrap(tiny_gpt2_model, tokenizer=fake_tokenizer)
    result = adapter.generate(
        messages=[{"role": "user", "content": "Hello there"}],
        max_new_tokens=3,
    )
    assert isinstance(result, Result)
    assert isinstance(result.text, str)
    assert isinstance(result.diagnostics, Diagnostics)


def test_hf_adapter_diagnostics_provider_and_method(tiny_gpt2_model, fake_tokenizer):
    import contextscope

    adapter = contextscope.wrap(tiny_gpt2_model, tokenizer=fake_tokenizer)
    result = adapter.generate(
        messages=[{"role": "user", "content": "Hello"}], max_new_tokens=3
    )
    diag = result.diagnostics
    assert diag.provider == "huggingface"
    assert diag.method == "attention"


def test_hf_adapter_attention_by_segment_present(tiny_gpt2_model, fake_tokenizer):
    import contextscope

    adapter = contextscope.wrap(tiny_gpt2_model, tokenizer=fake_tokenizer)
    result = adapter.generate(
        messages=[{"role": "user", "content": "Test message"}], max_new_tokens=3
    )
    diag = result.diagnostics
    assert diag.attention_by_segment is not None
    assert isinstance(diag.attention_by_segment, dict)


def test_hf_adapter_attention_by_segment_sums_to_one(tiny_gpt2_model, fake_tokenizer):
    import contextscope

    adapter = contextscope.wrap(tiny_gpt2_model, tokenizer=fake_tokenizer)
    result = adapter.generate(
        messages=[{"role": "user", "content": "Test message context"}], max_new_tokens=3
    )
    seg = result.diagnostics.attention_by_segment
    assert seg is not None
    total = sum(seg.values())
    assert abs(total - 1.0) < 0.05, f"segment mass should sum to ~1, got {total}"


def test_hf_adapter_scores_in_range(tiny_gpt2_model, fake_tokenizer):
    import contextscope

    adapter = contextscope.wrap(tiny_gpt2_model, tokenizer=fake_tokenizer)
    result = adapter.generate(
        messages=[{"role": "user", "content": "Short test"}], max_new_tokens=3
    )
    diag = result.diagnostics
    assert 0.0 <= diag.recency_bias <= 1.0
    assert 0.0 <= diag.ignored_early_context <= 1.0


def test_hf_adapter_context_token_count_positive(tiny_gpt2_model, fake_tokenizer):
    import contextscope

    adapter = contextscope.wrap(tiny_gpt2_model, tokenizer=fake_tokenizer)
    result = adapter.generate(
        messages=[{"role": "user", "content": "Count tokens"}], max_new_tokens=2
    )
    assert result.diagnostics.context_token_count > 0


def test_hf_adapter_layers_heads_params_accepted(tiny_gpt2_model, fake_tokenizer):
    import contextscope

    adapter = contextscope.wrap(tiny_gpt2_model, tokenizer=fake_tokenizer)
    result = adapter.generate(
        messages=[{"role": "user", "content": "Power user test"}],
        max_new_tokens=2,
        layers=[0],
        heads=[0],
    )
    assert isinstance(result, Result)


def test_hf_adapter_system_message_creates_system_segment(tiny_gpt2_model, fake_tokenizer):
    import contextscope

    adapter = contextscope.wrap(tiny_gpt2_model, tokenizer=fake_tokenizer)
    result = adapter.generate(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
        ],
        max_new_tokens=3,
    )
    seg = result.diagnostics.attention_by_segment
    # System message should produce a "system" key in the segment map
    assert "system" in seg
