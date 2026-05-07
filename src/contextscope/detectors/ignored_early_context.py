from __future__ import annotations

import math

from contextscope.config import DEFAULT_THRESHOLDS, Thresholds
from contextscope.detectors._segments import Segments
from contextscope.diagnostics import Warning


def score_ignored_early_attention(
    att_mass: list[float],
    segments: Segments,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> tuple[float, list[Warning]]:
    """Score how much the early context is ignored (HF/attention method).

    Score = 1 - (early_mass / uniform_baseline) — clamped to [0, 1].
    Score near 1 means the first 10% of context receives near-zero attention.
    """
    total_mass = sum(att_mass)
    if total_mass == 0:
        return 0.0, []

    start, end = segments.early
    segment_len = end - start
    if segment_len == 0:
        return 0.0, []

    early_mass = sum(att_mass[start:end])
    segment_fraction = segment_len / segments.total_len
    uniform_baseline = segment_fraction

    relative = (early_mass / total_mass) / uniform_baseline
    score = max(0.0, min(1.0, 1.0 - relative))

    evidence = {
        "early_mass_fraction": early_mass / total_mass,
        "uniform_baseline": uniform_baseline,
        "relative_attention": relative,
        "score": score,
    }

    warnings = _make_warnings(
        score,
        thresholds.ignored_early_warn,
        thresholds.ignored_early_high,
        code="IGNORED_EARLY_CONTEXT",
        msg=(
            f"Early segment ({100*segment_fraction:.0f}% of tokens) receives "
            f"{100*early_mass/total_mass:.1f}% of attention mass "
            f"({relative:.2f}x uniform, score={score:.2f})."
        ),
        evidence=evidence,
    )

    return score, warnings


def score_ignored_early_perturbation(
    baseline_text: str,
    no_early_text: str,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> tuple[float, list[Warning]]:
    """Score ignored early context via perturbation (Anthropic method).

    Drop-early: remove first ~10% of user content.
    High similarity after dropping early context → early context was being ignored.
    """
    similarity = _text_similarity(baseline_text, no_early_text)
    score = max(0.0, min(1.0, similarity))

    evidence = {"drop_early_similarity": similarity, "score": score}

    warnings = _make_warnings(
        score,
        thresholds.ignored_early_warn,
        thresholds.ignored_early_high,
        code="IGNORED_EARLY_CONTEXT",
        msg=(
            f"Dropping the first 10% of context changed output by only "
            f"{100*(1-similarity):.1f}% — early context may be ignored (score={score:.2f})."
        ),
        evidence=evidence,
    )

    return score, warnings


def score_ignored_early_logprobs(
    entropy_per_token: list[float],
) -> tuple[float, list[Warning]]:
    """Score ignored early context from output entropy (OpenAI proxy method).

    Mirror of recency bias: if entropy is lower in the first half of output,
    the model was more certain early — suggesting reliance on recent rather than early context.

    Returns severity="info" only.
    """
    if len(entropy_per_token) < 2:
        return 0.0, []

    mid = len(entropy_per_token) // 2
    h_first = sum(entropy_per_token[:mid]) / mid
    h_second = sum(entropy_per_token[mid:]) / max(1, len(entropy_per_token) - mid)
    max_h = math.log(5) if entropy_per_token else 1.0

    # Positive when second half is more uncertain (model less certain later → early may be ignored)
    score = max(0.0, min(1.0, (h_second - h_first) / max(max_h, 1e-9)))

    evidence = {
        "avg_entropy_first_half": h_first,
        "avg_entropy_second_half": h_second,
        "score": score,
    }

    warnings = []
    if score > 0.3:
        warnings.append(
            Warning(
                code="IGNORED_EARLY_CONTEXT",
                severity="info",
                message=(
                    f"Output entropy heuristic suggests possible ignored early context "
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
) -> list[Warning]:
    if score >= high_threshold:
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
