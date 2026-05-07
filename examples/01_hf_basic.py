"""Example: HuggingFace attention probing (Tier 1 — real attention).

Run:
    pip install contextscope[hf]
    python examples/01_hf_basic.py

Requires ~1GB download for Qwen2.5-0.5B-Instruct on first run.
Results show per-segment attention mass and degradation scores.
"""

from __future__ import annotations

import contextscope

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

LONG_CONTEXT = (
    "You are a helpful assistant. "
    + "Background context: " + ("The quick brown fox jumps over the lazy dog. " * 40)
    + "Question: What is 2 + 2?"
)

MESSAGES = [
    {"role": "system", "content": "You are a concise assistant. Answer briefly."},
    {"role": "user", "content": LONG_CONTEXT},
]


def main():
    print(f"Loading {MODEL_ID} with eager attention...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        attn_implementation="eager",
    )

    print("Wrapping with contextscope...")
    probe = contextscope.wrap(model, tokenizer=tokenizer)

    print("Generating response...")
    result = probe.generate(messages=MESSAGES, max_new_tokens=50)

    print(f"\nGenerated text: {result.text!r}\n")
    diag = result.diagnostics
    print(f"Provider:              {diag.provider}")
    print(f"Method:                {diag.method}")
    print(f"Context token count:   {diag.context_token_count}")
    print(f"Lost system prompt:    {diag.lost_system_prompt:.3f}" if diag.lost_system_prompt is not None else "Lost system prompt:    N/A")
    print(f"Recency bias:          {diag.recency_bias:.3f}")
    print(f"Ignored early context: {diag.ignored_early_context:.3f}")

    if diag.attention_by_segment:
        print("\nAttention by segment:")
        for seg, mass in diag.attention_by_segment.items():
            print(f"  {seg:8s}: {mass:.3f}")
        total = sum(diag.attention_by_segment.values())
        print(f"  {'total':8s}: {total:.3f}")

    if diag.warnings:
        print("\nWarnings:")
        for w in diag.warnings:
            print(f"  [{w.severity.upper()}] {w.code}: {w.message}")
    else:
        print("\nNo warnings.")


if __name__ == "__main__":
    main()
