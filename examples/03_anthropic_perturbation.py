"""Example: Anthropic perturbation probe (Tier 3).

Run:
    pip install contextscope[anthropic]
    ANTHROPIC_API_KEY=sk-ant-... python examples/03_anthropic_perturbation.py

WARNING: perturbation_probe=True makes 4 API calls per .create() instead of 1.
Each diagnosis costs ~$0.10-0.30 at Sonnet rates and 10-30s extra latency.
"""

from __future__ import annotations

import os

import contextscope

SYSTEM = "You are a concise assistant. Answer in one sentence."
MESSAGES = [
    {"role": "user", "content": "What is the capital of France?"},
]


def main():
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("Set ANTHROPIC_API_KEY to run this example.")
        return

    import anthropic

    print("Calling Anthropic API with perturbation_probe=True (4 calls total)...")
    client = contextscope.wrap(anthropic.Anthropic(), perturbation_probe=True)

    response = client.messages.create(
        model="claude-sonnet-4-6-20250219",
        system=SYSTEM,
        messages=MESSAGES,
        max_tokens=100,
    )

    text = " ".join(b.text for b in response.content if hasattr(b, "text"))
    print(f"\nResponse: {text!r}\n")
    diag = response.contextscope
    print(f"Provider:              {diag.provider}")
    print(f"Method:                {diag.method}")
    print(f"Context token count:   {diag.context_token_count}")
    lsp = f"{diag.lost_system_prompt:.3f}" if diag.lost_system_prompt is not None else "N/A"
    print(f"Lost system prompt:    {lsp}")
    print(f"Recency bias:          {diag.recency_bias:.3f}")
    print(f"Ignored early context: {diag.ignored_early_context:.3f}")

    if diag.warnings:
        print("\nWarnings:")
        for w in diag.warnings:
            print(f"  [{w.severity.upper()}] {w.code}: {w.message}")
    else:
        print("\nNo warnings.")


if __name__ == "__main__":
    main()
