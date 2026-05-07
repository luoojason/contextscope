from __future__ import annotations

from contextscope.config import DEFAULT_THRESHOLDS, Thresholds


def wrap(target, tokenizer=None, **opts):
    """Wrap an LLM model or client with contextscope diagnostics.

    Dispatch is by duck-typing — no SDK imports at module load time.

    Args:
        target: One of:
            - An HF CausalLM model (requires ``tokenizer=`` kwarg).
            - An OpenAI client (has ``.chat.completions``).
            - An Anthropic client (has ``.messages.create``).
        tokenizer: Required when target is an HF model.
        thresholds: Optional ``Thresholds`` instance to override warning levels.
        perturbation_probe: ``True`` to enable Anthropic perturbation probing
            (3 extra API calls per diagnosis). Default False.

    Returns:
        An adapter with the same interface as ``target`` plus contextscope diagnostics.

    Raises:
        MissingExtraError: If the required optional dependency is not installed.
        AttentionUnavailableError: If an HF model is not loaded with eager attention.
        ValueError: If the target type cannot be recognized.

    Examples::

        # HuggingFace — real attention probing
        import contextscope
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained("...", attn_implementation="eager")
        tokenizer = AutoTokenizer.from_pretrained("...")
        probe = contextscope.wrap(model, tokenizer=tokenizer)
        result = probe.generate(messages=[{"role": "user", "content": "Hello"}])

        # OpenAI — logprobs proxy
        from openai import OpenAI
        client = contextscope.wrap(OpenAI())
        response = client.chat.completions.create(model="gpt-4o-mini", messages=[...])
        print(response.contextscope)

        # Anthropic — perturbation probe (opt-in)
        import anthropic
        client = contextscope.wrap(anthropic.Anthropic(), perturbation_probe=True)
        response = client.messages.create(model="claude-sonnet-4-6", messages=[...])
        print(response.contextscope)
    """
    thresholds: Thresholds | None = opts.pop("thresholds", None)
    perturbation_probe: bool = opts.pop("perturbation_probe", False)

    if _is_hf_model(target, tokenizer):
        return _make_hf_adapter(target, tokenizer, thresholds)
    if _is_openai_client(target):
        return _make_openai_adapter(target, thresholds)
    if _is_anthropic_client(target):
        return _make_anthropic_adapter(target, thresholds, perturbation_probe)

    raise ValueError(
        f"Cannot recognize target type '{type(target).__name__}'. "
        "Pass an HF model (with tokenizer=tokenizer), an OpenAI client, "
        "or an Anthropic client."
    )


# ---------------------------------------------------------------------------
# Dispatch predicates (duck-typed — no SDK imports)
# ---------------------------------------------------------------------------


def _is_hf_model(target, tokenizer) -> bool:
    return hasattr(target, "config") and tokenizer is not None


def _is_openai_client(target) -> bool:
    return hasattr(target, "chat") and hasattr(getattr(target, "chat", None), "completions")


def _is_anthropic_client(target) -> bool:
    return hasattr(target, "messages") and hasattr(
        getattr(target, "messages", None), "create"
    )


# ---------------------------------------------------------------------------
# Adapter factories
# ---------------------------------------------------------------------------


def _make_hf_adapter(model, tokenizer, thresholds):
    from contextscope.adapters.huggingface import HFAdapter

    return HFAdapter(model, tokenizer, thresholds=thresholds or DEFAULT_THRESHOLDS)


def _make_openai_adapter(client, thresholds):
    from contextscope.adapters.openai import OpenAIAdapter

    return OpenAIAdapter(client, thresholds=thresholds or DEFAULT_THRESHOLDS)


def _make_anthropic_adapter(client, thresholds, perturbation_probe):
    from contextscope.adapters.anthropic import AnthropicAdapter

    return AnthropicAdapter(
        client,
        thresholds=thresholds or DEFAULT_THRESHOLDS,
        perturbation_probe=perturbation_probe,
    )
