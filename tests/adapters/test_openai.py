"""Tests for OpenAIAdapter using pytest-mock (no live API calls)."""

from __future__ import annotations


def _make_mock_openai_response(fixture_data: dict):
    """Parse the fixture JSON into a real OpenAI ChatCompletion object."""
    from openai.types.chat import ChatCompletion

    return ChatCompletion.model_validate(fixture_data)


# ---------------------------------------------------------------------------
# Basic wrap and dispatch
# ---------------------------------------------------------------------------


def test_openai_wrap_returns_adapter():
    from openai import OpenAI

    import contextscope
    from contextscope.adapters.openai import OpenAIAdapter

    client = OpenAI(api_key="test-key")
    wrapped = contextscope.wrap(client)
    assert isinstance(wrapped, OpenAIAdapter)


def test_openai_adapter_has_chat_completions():
    from openai import OpenAI

    import contextscope

    client = OpenAI(api_key="test-key")
    wrapped = contextscope.wrap(client)
    assert hasattr(wrapped, "chat")
    assert hasattr(wrapped.chat, "completions")
    assert hasattr(wrapped.chat.completions, "create")


# ---------------------------------------------------------------------------
# Diagnostics from mocked API response
# ---------------------------------------------------------------------------


def test_openai_response_has_contextscope(mocker, openai_fixture_data):
    from openai import OpenAI

    import contextscope

    client = OpenAI(api_key="test-key")
    mock_response = _make_mock_openai_response(openai_fixture_data)
    mocker.patch.object(client.chat.completions, "create", return_value=mock_response)

    wrapped = contextscope.wrap(client)
    response = wrapped.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
    )
    assert hasattr(response, "contextscope")


def test_openai_diagnostics_provider_and_method(mocker, openai_fixture_data):
    from openai import OpenAI

    import contextscope

    client = OpenAI(api_key="test-key")
    mock_response = _make_mock_openai_response(openai_fixture_data)
    mocker.patch.object(client.chat.completions, "create", return_value=mock_response)

    wrapped = contextscope.wrap(client)
    response = wrapped.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "test"}],
    )
    diag = response.contextscope
    assert diag.provider == "openai"
    assert diag.method == "logprobs"


def test_openai_diagnostics_has_output_entropy(mocker, openai_fixture_data):
    from openai import OpenAI

    import contextscope

    client = OpenAI(api_key="test-key")
    mock_response = _make_mock_openai_response(openai_fixture_data)
    mocker.patch.object(client.chat.completions, "create", return_value=mock_response)

    wrapped = contextscope.wrap(client)
    response = wrapped.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "test"}],
    )
    diag = response.contextscope
    assert diag.output_entropy is not None
    assert len(diag.output_entropy) > 0
    assert all(isinstance(h, float) for h in diag.output_entropy)


def test_openai_lost_system_prompt_is_none(mocker, openai_fixture_data):
    from openai import OpenAI

    import contextscope

    client = OpenAI(api_key="test-key")
    mock_response = _make_mock_openai_response(openai_fixture_data)
    mocker.patch.object(client.chat.completions, "create", return_value=mock_response)

    wrapped = contextscope.wrap(client)
    response = wrapped.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "test"}],
    )
    assert response.contextscope.lost_system_prompt is None


def test_openai_attention_by_segment_is_none(mocker, openai_fixture_data):
    from openai import OpenAI

    import contextscope

    client = OpenAI(api_key="test-key")
    mock_response = _make_mock_openai_response(openai_fixture_data)
    mocker.patch.object(client.chat.completions, "create", return_value=mock_response)

    wrapped = contextscope.wrap(client)
    response = wrapped.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "test"}],
    )
    assert response.contextscope.attention_by_segment is None


def test_openai_original_response_still_accessible(mocker, openai_fixture_data):
    from openai import OpenAI

    import contextscope

    client = OpenAI(api_key="test-key")
    mock_response = _make_mock_openai_response(openai_fixture_data)
    mocker.patch.object(client.chat.completions, "create", return_value=mock_response)

    wrapped = contextscope.wrap(client)
    response = wrapped.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "test"}],
    )
    # Proxy forwards attribute access to the underlying response
    assert hasattr(response, "choices")
    assert response.choices[0].message.content == "The capital of France is Paris."


def test_openai_scores_in_range(mocker, openai_fixture_data):
    from openai import OpenAI

    import contextscope

    client = OpenAI(api_key="test-key")
    mock_response = _make_mock_openai_response(openai_fixture_data)
    mocker.patch.object(client.chat.completions, "create", return_value=mock_response)

    wrapped = contextscope.wrap(client)
    response = wrapped.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "test"}],
    )
    diag = response.contextscope
    assert 0.0 <= diag.recency_bias <= 1.0
    assert 0.0 <= diag.ignored_early_context <= 1.0
