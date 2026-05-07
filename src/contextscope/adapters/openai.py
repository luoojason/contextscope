from __future__ import annotations

import math

from contextscope.config import DEFAULT_THRESHOLDS, Thresholds
from contextscope.detectors.ignored_early_context import score_ignored_early_logprobs
from contextscope.detectors.recency_bias import score_recency_bias_logprobs
from contextscope.diagnostics import Diagnostics, Warning


class _WrappedOpenAIResponse:
    """Thin wrapper that adds .contextscope to an OpenAI ChatCompletion response."""

    def __init__(self, response, diagnostics: Diagnostics):
        self._response = response
        self.contextscope = diagnostics

    def __getattr__(self, name: str):
        return getattr(self._response, name)

    def __repr__(self) -> str:
        return repr(self._response)


class _CompletionsProxy:
    def __init__(self, real_completions, thresholds: Thresholds):
        self._real = real_completions
        self._thresholds = thresholds

    def create(self, **kwargs):
        # Ensure logprobs are enabled for diagnostics
        kwargs["logprobs"] = True
        kwargs.setdefault("top_logprobs", 5)

        response = self._real.create(**kwargs)
        diagnostics = _compute_diagnostics(response, kwargs, self._thresholds)
        return _WrappedOpenAIResponse(response, diagnostics)

    def __getattr__(self, name: str):
        return getattr(self._real, name)


class _ChatProxy:
    def __init__(self, real_chat, thresholds: Thresholds):
        self.completions = _CompletionsProxy(real_chat.completions, thresholds)
        self._real = real_chat

    def __getattr__(self, name: str):
        return getattr(self._real, name)


class OpenAIAdapter:
    """Wraps an OpenAI client to add logprobs-based proxy diagnostics.

    This is a proxy-level adapter. Real attention is not available for closed models.
    Diagnostics are derived from output token log-probabilities (Shannon entropy).

    Limitations:
    - lost_system_prompt is always None (not detectable from output logprobs).
    - recency_bias and ignored_early_context are entropy heuristics (severity='info' only).
    - Use the HF adapter for mechanistic, attention-level diagnostics.
    """

    def __init__(self, client, thresholds: Thresholds | None = None):
        self._client = client
        self._thresholds = thresholds or DEFAULT_THRESHOLDS
        self.chat = _ChatProxy(client.chat, self._thresholds)

    def __getattr__(self, name: str):
        return getattr(self._client, name)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _compute_diagnostics(response, kwargs: dict, thresholds: Thresholds) -> Diagnostics:
    entropy_per_token = _extract_entropy(response)

    rb_score, rb_warnings = score_recency_bias_logprobs(entropy_per_token)
    iec_score, iec_warnings = score_ignored_early_logprobs(entropy_per_token)

    all_warnings: list[Warning] = rb_warnings + iec_warnings

    messages = kwargs.get("messages", [])
    context_token_count = _estimate_token_count(messages)
    model_name = kwargs.get("model", "openai-unknown")

    return Diagnostics(
        lost_system_prompt=None,
        recency_bias=rb_score,
        ignored_early_context=iec_score,
        attention_by_segment=None,
        output_entropy=entropy_per_token if entropy_per_token else None,
        warnings=all_warnings,
        provider="openai",
        method="logprobs",
        context_token_count=context_token_count,
        model_name=model_name,
    )


def _extract_entropy(response) -> list[float]:
    """Extract Shannon entropy (nats) per output token from OpenAI logprobs."""
    try:
        logprobs_content = response.choices[0].logprobs.content
    except (AttributeError, IndexError, TypeError):
        return []

    if not logprobs_content:
        return []

    entropies = []
    for tok_logprob in logprobs_content:
        top = getattr(tok_logprob, "top_logprobs", None)
        if not top:
            entropies.append(0.0)
            continue
        # Convert logprobs to probabilities and compute Shannon entropy
        log_probs = [t.logprob for t in top]
        probs = [math.exp(lp) for lp in log_probs]
        prob_sum = sum(probs)
        if prob_sum > 0:
            probs = [p / prob_sum for p in probs]
        h = -sum(p * math.log(p) for p in probs if p > 0)
        entropies.append(h)

    return entropies


def _estimate_token_count(messages: list[dict]) -> int:
    """Rough token estimate: ~4 chars per token."""
    total_chars = sum(len(str(m.get("content", ""))) for m in messages)
    return max(1, total_chars // 4)
