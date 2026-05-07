from __future__ import annotations

from contextscope.config import DEFAULT_THRESHOLDS, Thresholds
from contextscope.detectors.ignored_early_context import score_ignored_early_perturbation
from contextscope.detectors.lost_system_prompt import score_lost_system_prompt_perturbation
from contextscope.detectors.recency_bias import score_recency_bias_perturbation
from contextscope.diagnostics import Diagnostics, Warning


class _WrappedAnthropicResponse:
    """Thin wrapper that adds .contextscope to an Anthropic Message response."""

    def __init__(self, response, diagnostics: Diagnostics):
        self._response = response
        self.contextscope = diagnostics

    def __getattr__(self, name: str):
        return getattr(self._response, name)

    def __repr__(self) -> str:
        return repr(self._response)


class _MessagesProxy:
    def __init__(self, real_messages, thresholds: Thresholds, perturbation_probe: bool):
        self._real = real_messages
        self._thresholds = thresholds
        self._perturbation_probe = perturbation_probe

    def create(self, **kwargs):
        baseline = self._real.create(**kwargs)

        if not self._perturbation_probe:
            diagnostics = _minimal_diagnostics(baseline, kwargs, self._thresholds)
            return _WrappedAnthropicResponse(baseline, diagnostics)

        # Perturbation suite: 3 extra calls
        no_sys = self._real.create(**_drop_system(kwargs))
        reordered = self._real.create(**_reorder_context(kwargs))
        no_early = self._real.create(**_drop_early(kwargs))

        diagnostics = _compute_perturbation_diagnostics(
            baseline, no_sys, reordered, no_early, kwargs, self._thresholds
        )
        return _WrappedAnthropicResponse(baseline, diagnostics)

    def __getattr__(self, name: str):
        return getattr(self._real, name)


class AnthropicAdapter:
    """Wraps an Anthropic client to add perturbation-based context diagnostics.

    Anthropic exposes no logprobs or attention data. Diagnostics are derived from
    behavioral perturbations: re-running the call with modified context and measuring
    output divergence.

    Perturbation probe is opt-in (perturbation_probe=True) because it costs 3 extra
    API calls (~$0.10–0.30 at Sonnet rates) and 10–30s additional latency.

    Without perturbation_probe, only minimal provenance diagnostics are returned
    (all scores 0.0, no warnings).

    Usage::

        import anthropic, contextscope

        # Basic — no extra calls, no degradation scores
        client = contextscope.wrap(anthropic.Anthropic())

        # Perturbation probe — 3 extra calls, full degradation scores
        client = contextscope.wrap(anthropic.Anthropic(), perturbation_probe=True)
        response = client.messages.create(model="claude-sonnet-4-6", messages=[...])
        print(response.contextscope)
    """

    def __init__(self, client, thresholds: Thresholds | None = None, perturbation_probe: bool = False):
        self._client = client
        self._thresholds = thresholds or DEFAULT_THRESHOLDS
        self._perturbation_probe = perturbation_probe
        self.messages = _MessagesProxy(client.messages, self._thresholds, perturbation_probe)

    def __getattr__(self, name: str):
        return getattr(self._client, name)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_text(response) -> str:
    """Extract plain text from an Anthropic Message response."""
    try:
        content = response.content
        if isinstance(content, list):
            return " ".join(
                block.text for block in content if hasattr(block, "text")
            )
        return str(content)
    except Exception:
        return ""


def _minimal_diagnostics(response, kwargs: dict, thresholds: Thresholds) -> Diagnostics:
    """Return minimal diagnostics when perturbation_probe is False."""
    has_system = "system" in kwargs and bool(kwargs["system"])
    messages = kwargs.get("messages", [])
    context_chars = sum(len(str(m.get("content", ""))) for m in messages)
    if has_system:
        context_chars += len(str(kwargs["system"]))

    return Diagnostics(
        lost_system_prompt=None,
        recency_bias=0.0,
        ignored_early_context=0.0,
        attention_by_segment=None,
        output_entropy=None,
        warnings=[],
        provider="anthropic",
        method="perturbation",
        context_token_count=max(1, context_chars // 4),
        model_name=kwargs.get("model", "anthropic-unknown"),
    )


def _compute_perturbation_diagnostics(
    baseline, no_sys, reordered, no_early, kwargs: dict, thresholds: Thresholds
) -> Diagnostics:
    baseline_text = _extract_text(baseline)
    no_sys_text = _extract_text(no_sys)
    reordered_text = _extract_text(reordered)
    no_early_text = _extract_text(no_early)

    has_system = "system" in kwargs and bool(kwargs["system"])
    if has_system:
        lsp_score, lsp_warnings = score_lost_system_prompt_perturbation(
            baseline_text, no_sys_text, thresholds
        )
    else:
        lsp_score, lsp_warnings = None, []

    rb_score, rb_warnings = score_recency_bias_perturbation(
        baseline_text, reordered_text, thresholds
    )
    iec_score, iec_warnings = score_ignored_early_perturbation(
        baseline_text, no_early_text, thresholds
    )

    all_warnings: list[Warning] = lsp_warnings + rb_warnings + iec_warnings

    messages = kwargs.get("messages", [])
    context_chars = sum(len(str(m.get("content", ""))) for m in messages)
    if has_system:
        context_chars += len(str(kwargs["system"]))

    return Diagnostics(
        lost_system_prompt=lsp_score,
        recency_bias=rb_score,
        ignored_early_context=iec_score,
        attention_by_segment=None,
        output_entropy=None,
        warnings=all_warnings,
        provider="anthropic",
        method="perturbation",
        context_token_count=max(1, context_chars // 4),
        model_name=kwargs.get("model", "anthropic-unknown"),
    )


def _drop_system(kwargs: dict) -> dict:
    return {k: v for k, v in kwargs.items() if k != "system"}


def _reorder_context(kwargs: dict) -> dict:
    kw = dict(kwargs)
    msgs = list(kw.get("messages", []))
    if len(msgs) >= 2:
        mid = len(msgs) // 2
        kw["messages"] = msgs[mid:] + msgs[:mid]
    return kw


def _drop_early(kwargs: dict) -> dict:
    kw = dict(kwargs)
    msgs = list(kw.get("messages", []))
    # Find first user message and drop first ~10% of its content
    for i, m in enumerate(msgs):
        if m.get("role") == "user":
            content = str(m.get("content", ""))
            drop_n = max(1, len(content) // 10)
            msgs[i] = {**m, "content": content[drop_n:]}
            break
    kw["messages"] = msgs
    return kw
