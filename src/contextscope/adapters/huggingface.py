from __future__ import annotations

from contextscope.config import DEFAULT_THRESHOLDS, Thresholds
from contextscope.detectors._segments import Segments, compute_segments
from contextscope.detectors.ignored_early_context import score_ignored_early_attention
from contextscope.detectors.lost_system_prompt import score_lost_system_prompt_attention
from contextscope.detectors.recency_bias import score_recency_bias_attention
from contextscope.diagnostics import Diagnostics, Result, Warning
from contextscope.exceptions import AttentionUnavailableError, MissingExtraError


class HFAdapter:
    """Wraps a HuggingFace causal LM to surface real attention-based diagnostics.

    The model MUST be loaded with attn_implementation='eager'. SDPA and Flash
    Attention backends silently return None for attention tensors — this adapter
    raises immediately rather than producing empty diagnostics.

    Usage::

        from transformers import AutoModelForCausalLM, AutoTokenizer
        import contextscope

        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-0.5B-Instruct", attn_implementation="eager"
        )
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
        probe = contextscope.wrap(model, tokenizer=tokenizer)
        result = probe.generate(messages=[{"role": "user", "content": "..."}])
        print(result.diagnostics)
    """

    def __init__(self, model, tokenizer, thresholds: Thresholds | None = None):
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise MissingExtraError(
                "torch is required. Run: pip install contextscope[hf]"
            ) from exc

        impl = getattr(getattr(model, "config", None), "_attn_implementation", None)
        if impl != "eager":
            raise AttentionUnavailableError(
                f"Model must be loaded with attn_implementation='eager' (got {impl!r}). "
                "SDPA and Flash Attention backends silently return None for attention tensors. "
                "Reload with: AutoModelForCausalLM.from_pretrained(..., attn_implementation='eager')"
            )

        self._model = model
        self._tokenizer = tokenizer
        self._thresholds = thresholds or DEFAULT_THRESHOLDS

    def generate(
        self,
        messages: list[dict],
        max_new_tokens: int = 200,
        layers: list[int] | None = None,
        heads: list[int] | None = None,
    ) -> Result:
        """Generate a response and return it with full attention diagnostics.

        Args:
            messages: Chat messages in OpenAI format [{"role": ..., "content": ...}].
            max_new_tokens: Maximum tokens to generate.
            layers: Layer indices to aggregate over. None = all layers.
            heads: Head indices to aggregate over. None = all heads.

        Returns:
            Result with .text and .diagnostics.
        """
        import torch

        input_ids, segments = _build_prompt(messages, self._tokenizer)

        with torch.no_grad():
            out = self._model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                output_attentions=True,
                return_dict_in_generate=True,
                use_cache=True,
            )

        if out.attentions is None:
            raise AttentionUnavailableError(
                "model.generate() returned None for attentions. "
                "Ensure the model was loaded with attn_implementation='eager'."
            )

        input_len = input_ids.shape[1]
        att_mass = _aggregate_attention(out.attentions, layers, heads, input_len)
        diagnostics = _run_detectors(att_mass, segments, self._thresholds, self._model)

        # Decode generated tokens (skip input)
        generated_ids = out.sequences[0, input_len:]
        text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)

        return Result(text=text, diagnostics=diagnostics)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_prompt(
    messages: list[dict], tokenizer
) -> tuple:  # (input_ids: Tensor, segments: Segments)
    """Tokenize messages and compute segment boundaries."""
    import torch

    # Try apply_chat_template first (works with any HF-compatible tokenizer)
    try:
        token_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        input_ids = torch.tensor([token_ids], dtype=torch.long)
    except Exception:
        # Fallback for custom/fake tokenizers in tests
        text = " ".join(str(m.get("content", "")) for m in messages)
        encoded = tokenizer(text, return_tensors="pt")
        input_ids = encoded["input_ids"]

    # Estimate system token length by tokenizing raw content (avoids template overhead)
    system_msgs = [m for m in messages if m.get("role") == "system"]
    system_len = 0
    if system_msgs:
        system_text = " ".join(m.get("content", "") for m in system_msgs)
        try:
            enc = tokenizer(system_text, return_tensors="pt")
            system_len = enc["input_ids"].shape[1]
        except Exception:
            system_len = 0

    total_len = input_ids.shape[1]
    segments = compute_segments(total_len, system_len)
    return input_ids, segments


def _aggregate_attention(
    attentions: tuple,
    layers: list[int] | None,
    heads: list[int] | None,
    input_len: int,
) -> list[float]:
    """Aggregate per-token, per-layer attention into a 1-D mass vector over input tokens.

    attentions: tuple of tuples — outer = generation steps, inner = layers.
    Each element: Tensor of shape (batch, num_heads, query_len, key_len).

    Returns normalized list of length input_len (sums to ~1.0).
    """
    import torch

    acc = torch.zeros(input_len)

    for step_attns in attentions:
        # step_attns: tuple of (batch, num_heads, query_len, key_len) per layer
        if layers is not None:
            selected_layers = [step_attns[i] for i in layers if i < len(step_attns)]
        else:
            selected_layers = list(step_attns)

        if not selected_layers:
            continue

        # Each: (batch, num_heads, query_len, key_len) — take last query row, slice to input
        step_mass = torch.zeros(input_len)
        count = 0
        for layer_attn in selected_layers:
            # layer_attn: (batch=1, num_heads, query_len, key_len)
            key_len = layer_attn.shape[-1]
            actual_input = min(input_len, key_len)

            # Take the last query position (generated token attending to context)
            attn_row = layer_attn[0, :, -1, :actual_input]  # (num_heads, actual_input)

            if heads is not None:
                valid_heads = [h for h in heads if h < attn_row.shape[0]]
                attn_row = attn_row[valid_heads, :] if valid_heads else attn_row

            # Mean across heads → (actual_input,)
            head_mean = attn_row.mean(dim=0)

            if actual_input < input_len:
                padded = torch.zeros(input_len)
                padded[:actual_input] = head_mean
                step_mass += padded
            else:
                step_mass += head_mean

            count += 1

        if count > 0:
            acc += step_mass / count

    total = acc.sum().item()
    if total > 0:
        acc = acc / total

    return acc.tolist()


def _run_detectors(
    att_mass: list[float],
    segments: Segments,
    thresholds: Thresholds,
    model,
) -> Diagnostics:
    """Run all three detectors and assemble a Diagnostics object."""
    lsp_score, lsp_warnings = score_lost_system_prompt_attention(
        att_mass, segments, thresholds
    )
    rb_score, rb_warnings = score_recency_bias_attention(att_mass, segments, thresholds)
    iec_score, iec_warnings = score_ignored_early_attention(att_mass, segments, thresholds)

    all_warnings: list[Warning] = lsp_warnings + rb_warnings + iec_warnings

    # Compute per-segment attention mass for the diagnostics payload
    seg_mass = _segment_mass(att_mass, segments)

    model_name = getattr(getattr(model, "config", None), "name_or_path", "unknown")
    if not model_name or model_name == "unknown":
        model_name = type(model).__name__

    return Diagnostics(
        lost_system_prompt=lsp_score,
        recency_bias=rb_score,
        ignored_early_context=iec_score,
        attention_by_segment=seg_mass,
        output_entropy=None,
        warnings=all_warnings,
        provider="huggingface",
        method="attention",
        context_token_count=segments.total_len,
        model_name=model_name,
    )


def _segment_mass(att_mass: list[float], segments: Segments) -> dict[str, float]:
    total = sum(att_mass) or 1.0
    result: dict[str, float] = {}
    if segments.system is not None:
        s, e = segments.system
        result["system"] = sum(att_mass[s:e]) / total
    s, e = segments.early
    result["early"] = sum(att_mass[s:e]) / total
    s, e = segments.middle
    result["middle"] = sum(att_mass[s:e]) / total
    s, e = segments.recent
    result["recent"] = sum(att_mass[s:e]) / total
    return result
