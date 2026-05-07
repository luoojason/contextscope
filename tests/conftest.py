"""Shared test fixtures for contextscope.

HF model fixtures build tiny GPT2 models from config — fully offline, no download.
OpenAI/Anthropic fixtures load pre-recorded JSON responses from tests/fixtures/.
"""

from __future__ import annotations

import json
import pathlib

import pytest

FIXTURES_DIR = pathlib.Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# HuggingFace fixtures (fully offline — model created from config)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def tiny_gpt2_config():
    from transformers import GPT2Config

    cfg = GPT2Config(
        vocab_size=50,
        n_positions=64,
        n_embd=16,
        n_layer=2,
        n_head=2,
        n_inner=32,
        attn_pdrop=0.0,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
    )
    # Force eager attention so output_attentions=True returns real tensors
    cfg._attn_implementation = "eager"
    return cfg


@pytest.fixture(scope="session")
def tiny_gpt2_model(tiny_gpt2_config):
    from transformers import GPT2LMHeadModel

    model = GPT2LMHeadModel(tiny_gpt2_config)
    model.eval()
    return model


@pytest.fixture(scope="session")
def fake_tokenizer(tiny_gpt2_config):
    """Offline tokenizer stub that produces valid token IDs for the tiny GPT2 model."""

    class _FakeTok:
        eos_token_id = 1
        pad_token_id = 0
        vocab_size = tiny_gpt2_config.vocab_size

        def __call__(self, text, return_tensors=None, **kwargs):
            import torch

            if isinstance(text, list):
                text = " ".join(str(t) for t in text)
            text = str(text)
            # Map chars to token IDs safely within vocab range [2, vocab_size-1]
            ids = [(ord(c) % (self.vocab_size - 2)) + 2 for c in text[:30]] or [2, 3]
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor([ids], dtype=torch.long),
                    "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
                }
            return {"input_ids": [ids]}

        def decode(self, token_ids, skip_special_tokens=True, **kwargs):
            if hasattr(token_ids, "tolist"):
                token_ids = token_ids.tolist()
            return " ".join(str(t) for t in token_ids if t > 1)

        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True, **kwargs
        ):
            text = " ".join(f"<{m['role']}> {m['content']}" for m in messages)
            if tokenize:
                return [(ord(c) % (self.vocab_size - 2)) + 2 for c in text[:30]] or [2, 3]
            return text

    return _FakeTok()


@pytest.fixture
def sdpa_model(tiny_gpt2_config):
    """A model config that reports sdpa — should trigger AttentionUnavailableError."""
    from transformers import GPT2Config, GPT2LMHeadModel

    cfg = GPT2Config(vocab_size=50, n_positions=64, n_embd=16, n_layer=2, n_head=2)
    cfg._attn_implementation = "sdpa"
    return GPT2LMHeadModel(cfg)


# ---------------------------------------------------------------------------
# OpenAI / Anthropic JSON fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def openai_fixture_data():
    with open(FIXTURES_DIR / "openai_responses.json") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def anthropic_fixture_data():
    with open(FIXTURES_DIR / "anthropic_responses.json") as f:
        return json.load(f)
