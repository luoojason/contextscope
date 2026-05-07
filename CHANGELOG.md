# Changelog

All notable changes to contextscope are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] — 2026-05-06

### Added
- `contextscope.wrap(target, tokenizer=None, **opts)` — single dispatch entry point
- HuggingFace adapter: real attention probing via `output_attentions=True`
  - Aggregated attention mass per input token across all layers and heads
  - Configurable `layers` and `heads` slices for power users
  - Hard enforcement of `attn_implementation="eager"` — SDPA/Flash silently return `None`
- OpenAI adapter: logprobs-based proxy diagnostics (Shannon entropy per output token)
- Anthropic adapter: opt-in perturbation probe (`perturbation_probe=True`)
  - 3 extra API calls: drop-system, reorder-context, drop-early
- Three context-degradation detectors: lost_system_prompt, recency_bias, ignored_early_context
- `Diagnostics` and `Warning` frozen dataclasses with structured warning codes
- `Thresholds` named constants in `contextscope.config` (calibration in progress)
- Zero mandatory runtime dependencies — extras gate all heavy deps
