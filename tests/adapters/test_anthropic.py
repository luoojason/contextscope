"""Tests for AnthropicAdapter using pytest-mock (no live API calls)."""

from __future__ import annotations


def _make_mock_anthropic_response(data: dict):
    """Parse a fixture dict into a real Anthropic Message object."""
    from anthropic.types import Message

    return Message.model_validate(data)


# ---------------------------------------------------------------------------
# Basic wrap and dispatch
# ---------------------------------------------------------------------------


def test_anthropic_wrap_returns_adapter():
    import anthropic

    import contextscope
    from contextscope.adapters.anthropic import AnthropicAdapter

    client = anthropic.Anthropic(api_key="test-key")
    wrapped = contextscope.wrap(client)
    assert isinstance(wrapped, AnthropicAdapter)


def test_anthropic_adapter_perturbation_flag_defaults_false():
    import anthropic

    import contextscope

    client = anthropic.Anthropic(api_key="test-key")
    wrapped = contextscope.wrap(client)
    assert wrapped._perturbation_probe is False


def test_anthropic_adapter_perturbation_flag_set():
    import anthropic

    import contextscope

    client = anthropic.Anthropic(api_key="test-key")
    wrapped = contextscope.wrap(client, perturbation_probe=True)
    assert wrapped._perturbation_probe is True


# ---------------------------------------------------------------------------
# Without perturbation probe
# ---------------------------------------------------------------------------


def test_anthropic_without_probe_makes_one_call(mocker, anthropic_fixture_data):
    import anthropic

    import contextscope

    client = anthropic.Anthropic(api_key="test-key")
    mock_response = _make_mock_anthropic_response(anthropic_fixture_data["baseline"])
    mock_create = mocker.patch.object(client.messages, "create", return_value=mock_response)

    wrapped = contextscope.wrap(client)
    wrapped.messages.create(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=50,
    )
    assert mock_create.call_count == 1


def test_anthropic_without_probe_returns_contextscope(mocker, anthropic_fixture_data):
    import anthropic

    import contextscope

    client = anthropic.Anthropic(api_key="test-key")
    mock_response = _make_mock_anthropic_response(anthropic_fixture_data["baseline"])
    mocker.patch.object(client.messages, "create", return_value=mock_response)

    wrapped = contextscope.wrap(client)
    response = wrapped.messages.create(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=50,
    )
    assert hasattr(response, "contextscope")
    diag = response.contextscope
    assert diag.provider == "anthropic"
    assert diag.method == "perturbation"


def test_anthropic_without_probe_all_scores_zero(mocker, anthropic_fixture_data):
    import anthropic

    import contextscope

    client = anthropic.Anthropic(api_key="test-key")
    mock_response = _make_mock_anthropic_response(anthropic_fixture_data["baseline"])
    mocker.patch.object(client.messages, "create", return_value=mock_response)

    wrapped = contextscope.wrap(client)
    response = wrapped.messages.create(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=50,
    )
    diag = response.contextscope
    assert diag.recency_bias == 0.0
    assert diag.ignored_early_context == 0.0
    assert diag.lost_system_prompt is None


# ---------------------------------------------------------------------------
# With perturbation probe
# ---------------------------------------------------------------------------


def test_anthropic_with_probe_makes_four_calls(mocker, anthropic_fixture_data):
    import anthropic

    import contextscope

    client = anthropic.Anthropic(api_key="test-key")
    responses = [
        _make_mock_anthropic_response(anthropic_fixture_data["baseline"]),
        _make_mock_anthropic_response(anthropic_fixture_data["no_system"]),
        _make_mock_anthropic_response(anthropic_fixture_data["reordered"]),
        _make_mock_anthropic_response(anthropic_fixture_data["no_early"]),
    ]
    mock_create = mocker.patch.object(client.messages, "create", side_effect=responses)

    wrapped = contextscope.wrap(client, perturbation_probe=True)
    wrapped.messages.create(
        model="claude-sonnet-4-6",
        system="You are helpful.",
        messages=[{"role": "user", "content": "Tell me about Paris " * 5}],
        max_tokens=50,
    )
    assert mock_create.call_count == 4


def test_anthropic_with_probe_returns_contextscope(mocker, anthropic_fixture_data):
    import anthropic

    import contextscope

    client = anthropic.Anthropic(api_key="test-key")
    responses = [
        _make_mock_anthropic_response(anthropic_fixture_data["baseline"]),
        _make_mock_anthropic_response(anthropic_fixture_data["no_system"]),
        _make_mock_anthropic_response(anthropic_fixture_data["reordered"]),
        _make_mock_anthropic_response(anthropic_fixture_data["no_early"]),
    ]
    mocker.patch.object(client.messages, "create", side_effect=responses)

    wrapped = contextscope.wrap(client, perturbation_probe=True)
    response = wrapped.messages.create(
        model="claude-sonnet-4-6",
        system="You are helpful.",
        messages=[{"role": "user", "content": "Tell me about Paris."}],
        max_tokens=50,
    )
    assert hasattr(response, "contextscope")
    diag = response.contextscope
    assert diag.provider == "anthropic"
    assert diag.method == "perturbation"


def test_anthropic_with_probe_scores_in_range(mocker, anthropic_fixture_data):
    import anthropic

    import contextscope

    client = anthropic.Anthropic(api_key="test-key")
    responses = [
        _make_mock_anthropic_response(anthropic_fixture_data["baseline"]),
        _make_mock_anthropic_response(anthropic_fixture_data["no_system"]),
        _make_mock_anthropic_response(anthropic_fixture_data["reordered"]),
        _make_mock_anthropic_response(anthropic_fixture_data["no_early"]),
    ]
    mocker.patch.object(client.messages, "create", side_effect=responses)

    wrapped = contextscope.wrap(client, perturbation_probe=True)
    response = wrapped.messages.create(
        model="claude-sonnet-4-6",
        system="You are helpful.",
        messages=[{"role": "user", "content": "Tell me about Paris."}],
        max_tokens=50,
    )
    diag = response.contextscope
    assert 0.0 <= diag.recency_bias <= 1.0
    assert 0.0 <= diag.ignored_early_context <= 1.0


def test_anthropic_original_response_proxied(mocker, anthropic_fixture_data):
    import anthropic

    import contextscope

    client = anthropic.Anthropic(api_key="test-key")
    mock_response = _make_mock_anthropic_response(anthropic_fixture_data["baseline"])
    mocker.patch.object(client.messages, "create", return_value=mock_response)

    wrapped = contextscope.wrap(client)
    response = wrapped.messages.create(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=50,
    )
    # Proxy forwards attribute access to underlying response
    assert hasattr(response, "content")
    assert response.role == "assistant"
