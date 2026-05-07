from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Warning:
    code: Literal["LOST_SYSTEM_PROMPT", "RECENCY_BIAS", "IGNORED_EARLY_CONTEXT"]
    severity: Literal["info", "warn", "high"]
    message: str
    evidence: dict[str, float]


@dataclass(frozen=True)
class Diagnostics:
    # Aggregate degradation scores (0–1, higher = more degraded). Raw, no thresholding.
    lost_system_prompt: float | None  # None if no system prompt or not detectable
    recency_bias: float
    ignored_early_context: float

    # Per-segment attention mass (HF only; None for closed providers)
    attention_by_segment: dict[str, float] | None
    # e.g. {"system": 0.05, "early": 0.10, "middle": 0.40, "recent": 0.45}

    # Output-side proxies (HF + OpenAI; None for Anthropic)
    output_entropy: list[float] | None  # per generated token, in nats

    # Structured warnings
    warnings: list[Warning]

    # Provenance
    provider: Literal["huggingface", "openai", "anthropic"]
    method: Literal["attention", "logprobs", "perturbation"]
    context_token_count: int
    model_name: str


@dataclass(frozen=True)
class Result:
    """Return type from HFAdapter.generate()."""

    text: str
    diagnostics: Diagnostics
