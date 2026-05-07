"""Example: OpenAI logprobs proxy diagnostics (Tier 2).

Run:
    pip install contextscope[openai]
    OPENAI_API_KEY=sk-... python examples/02_openai_logprobs.py

Note: lost_system_prompt is always None for OpenAI — logprobs cannot detect
which part of the context the model attended to. Use HF adapter for that.
"""

from __future__ import annotations

import os

import contextscope

MESSAGES = [
    {"role": "system", "content": "You are a concise assistant. Answer in one sentence."},
    {"role": "user", "content": "What is the capital of France?"},
]


def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY to run this example.")
        return

    from openai import OpenAI

    client = contextscope.wrap(OpenAI())
    print("Calling OpenAI API with logprobs enabled...")

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=MESSAGES,
    )

    print(f"\nResponse: {response.choices[0].message.content!r}\n")
    diag = response.contextscope
    print(f"Provider:              {diag.provider}")
    print(f"Method:                {diag.method}")
    print(f"Context token count:   {diag.context_token_count}")
    print(f"Lost system prompt:    {diag.lost_system_prompt}  (not detectable via logprobs)")
    print(f"Recency bias:          {diag.recency_bias:.3f}  (entropy heuristic)")
    print(f"Ignored early context: {diag.ignored_early_context:.3f}  (entropy heuristic)")

    if diag.output_entropy:
        avg_h = sum(diag.output_entropy) / len(diag.output_entropy)
        print(f"\nOutput entropy: {len(diag.output_entropy)} tokens, avg={avg_h:.3f} nats")

    if diag.warnings:
        print("\nWarnings (info-level only for logprobs proxy):")
        for w in diag.warnings:
            print(f"  [{w.severity.upper()}] {w.code}: {w.message}")
    else:
        print("\nNo warnings.")


if __name__ == "__main__":
    main()
