from dataclasses import dataclass


@dataclass
class Thresholds:
    """Named constants for warning thresholds.

    All values are calibration-in-progress defaults. Override by passing a
    custom Thresholds instance to wrap(thresholds=...).

    Score semantics: 0 = no degradation, 1 = maximum degradation.
    """

    # lost_system_prompt: fraction of uniform baseline below which the system prompt
    # is considered under-attended. score = 1 - relative_attention (clamped 0-1).
    lost_system_prompt_warn: float = 0.5
    lost_system_prompt_high: float = 0.8

    # recency_bias: concentration multiplier relative to uniform attention.
    # score = (recent_mass / 0.10) / uniform — capped at 1.0.
    recency_bias_warn: float = 0.5
    recency_bias_high: float = 0.8

    # ignored_early_context: inverse of early-context attention relative to uniform.
    # score = 1 - (early_mass * 10) — clamped 0-1.
    ignored_early_warn: float = 0.5
    ignored_early_high: float = 0.8


DEFAULT_THRESHOLDS = Thresholds()
