from __future__ import annotations

import math

from contextscope.config import DEFAULT_THRESHOLDS, Thresholds
from contextscope.detectors._segments import Segments
from contextscope.diagnostics import Warning


def score_recency_bias_attention(
    att_mass: list[float],
    segments: Segments,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> tuple[float, list[Warning]]:
    """Score recency bias from attention mass (HF/attention method).

    Score = (recent_segment_mass / segment_fraction) / uniform — capped at 1.
    Score near 1 means the last 10% of context absorbs disproportionate attention.
    """
    total_mass = sum(att_mass)
    if total_mass == 0:
        return 0.0, []

    start, end = segments.recent
    segment_len = end - start
    if segment_len == 0:
        return 0.0, []

    recent_mass = sum(att_mass[start:end])
    segment_fraction = segment_len / segments.total_len
    uniform_baseline = segment_fraction

    relative = (recent_mass / total_mass) / uniform_baseline
    # Score: 0 = exactly uniform, approaching 1 = all attention in recent segment
    score = max(0.0, min(1.0, (relative - 1.0) / (1.0 / segment_fraction - 1.0)))

    evidence = {
        "recent_mass_fraction": recent_mass / total_mass,
        "uniform_baseline": uniform_baseline,
        "relative_attention": relative,
        "score": score,
    }

    warnings = _make_warnings(
        score,
        thresholds.recency_bias_warn,
        thresholds.recency_bias_high,
        code="RECENCY_BIAS",
        msg=(
            f"Recent segment ({100*segment_fraction:.0f}% of tokens) receives "
            f"{100*recent_mass/total_mass:.1f}% of attention mass "
            f"({relative:.1f}x uniform, score={score:.2f})."
        ),
        evidence=evidence,
        severity_cap="high",
    )

    return score, warnings


def score_recency_bias_perturbation(
    baseline_text: str,
    reordered_text: str,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> tuple[float, list[Warning]]:
    """Score recency bias via perturbation (Anthropic method).

    Reorder: move second half of context to the front.
    High divergence (low similarity) suggests the model was order/recency-sensitive.
    """
    similarity = _text_similarity(baseline_text, reordered_text)
    # High divergence when context is reordered → model relied on position → recency bias
    score = max(0.0, min(1.0, 1.0 - similarity))

    evidence = {"reorder_similarity": similarity, "score": score}

    warnings = _make_warnings(
        score,
        thresholds.recency_bias_warn,
        thresholds.recency_bias_high,
        code="RECENCY_BIAS",
        msg=(
            f"Reordering context halves changed output by {100*(1-similarity):.1f}% "
            f"— model appears sensitive to context position (score={score:.2f})."
        ),
        evidence=evidence,
        severity_cap="high",
    )

    return score, warnings


def score_recency_bias_logprobs(
    entropy_per_token: list[float],
) -> tuple[float, list[Warning]]:
    """Score recency bias from output logprobs entropy (OpenAI proxy method).

    Heuristic: if entropy is higher in the first half of the output than the second,
    the model gained certainty as it produced tokens — consistent with recency bias
    (relying on recently attended context).

    Returns severity="info" only — this is a weak proxy, not a direct attention signal.
    """
    if len(entropy_per_token) < 2:
        return 0.0, []

    mid = len(entropy_per_token) // 2
    h_first = sum(entropy_per_token[:mid]) / mid
    h_second = sum(entropy_per_token[mid:]) / max(1, len(entropy_per_token) - mid)
    max_h = math.log(5) if entropy_per_token else 1.0  # log(top_logprobs=5)

    # Positive when first half is more uncertain than second (certainty gained = recency)
    score = max(0.0, min(1.0, (h_first - h_second) / max(max_h, 1e-9)))

    evidence = {
        "avg_entropy_first_half": h_first,
        "avg_entropy_second_half": h_second,
        "score": score,
    }

    # Always info-only for logprobs proxy
    warnings = []
    if score > 0.3:
        warnings.append(
            Warning(
                code="RECENCY_BIAS",
                severity="info",
                message=(
                    f"Output entropy heuristic suggests possible recency bias "
                    f"(score={score:.2f}). Use HF adapter for definitive attention data."
                ),
                evidence=evidence,
            )
        )

    return score, warnings


def _make_warnings(
    score: float,
    warn_threshold: float,
    high_threshold: float,
    code: str,
    msg: str,
    evidence: dict[str, float],
    severity_cap: str = "high",
) -> list[Warning]:
    if score >= high_threshold and severity_cap == "high":
        return [Warning(code=code, severity="high", message=msg, evidence=evidence)]  # type: ignore[arg-type]
    if score >= warn_threshold:
        return [Warning(code=code, severity="warn", message=msg, evidence=evidence)]  # type: ignore[arg-type]
    return []


def _text_similarity(a: str, b: str) -> float:
    a, b = a[:300], b[:300]
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    max_len = max(len(a), len(b))
    return 1.0 - _edit_distance(a, b) / max_len


def _edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]
