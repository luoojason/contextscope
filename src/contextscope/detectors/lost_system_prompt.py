from __future__ import annotations

from contextscope.config import DEFAULT_THRESHOLDS, Thresholds
from contextscope.detectors._segments import Segments
from contextscope.detectors._utils import text_similarity
from contextscope.diagnostics import Warning


def score_lost_system_prompt_attention(
    att_mass: list[float],
    segments: Segments,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> tuple[float | None, list[Warning]]:
    """Score how much attention the system prompt receives (HF/attention method).

    Returns:
        (score, warnings) where score is None if no system prompt is present.
        score of 1.0 = system prompt receives zero attention; 0.0 = uniform share.
    """
    if segments.system is None:
        return None, []

    start, end = segments.system
    system_len = end - start
    if system_len == 0:
        return None, []

    total_mass = sum(att_mass)
    if total_mass == 0:
        return None, []

    system_mass = sum(att_mass[start:end])
    uniform_baseline = system_len / segments.total_len

    # relative_attention: 1.0 = exactly uniform, <1 = under-attended
    relative = (system_mass / total_mass) / uniform_baseline
    score = max(0.0, min(1.0, 1.0 - relative))

    evidence = {
        "system_mass_fraction": system_mass / total_mass,
        "uniform_baseline": uniform_baseline,
        "relative_attention": relative,
        "score": score,
    }

    warnings = _make_warnings(
        score,
        thresholds.lost_system_prompt_warn,
        thresholds.lost_system_prompt_high,
        code="LOST_SYSTEM_PROMPT",
        msg=(
            f"System prompt receives {100 * system_mass / total_mass:.1f}% of attention mass "
            f"vs {100 * uniform_baseline:.1f}% uniform baseline (score={score:.2f})."
        ),
        evidence=evidence,
    )

    return score, warnings


def score_lost_system_prompt_perturbation(
    baseline_text: str,
    no_system_text: str,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> tuple[float, list[Warning]]:
    """Score via perturbation: similarity between baseline and no-system-prompt output.

    High similarity → system prompt was likely already being ignored.

    Returns:
        (score, warnings) where score ≈ 1 means system prompt was fully ignored.
    """
    score = text_similarity(baseline_text, no_system_text)

    evidence = {"output_similarity": score}

    warnings = _make_warnings(
        score,
        thresholds.lost_system_prompt_warn,
        thresholds.lost_system_prompt_high,
        code="LOST_SYSTEM_PROMPT",
        msg=(
            f"Output with and without system prompt has {100*score:.1f}% text similarity "
            f"— system prompt may be ignored."
        ),
        evidence=evidence,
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
