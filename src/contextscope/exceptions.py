class MissingExtraError(ImportError):
    """Raised when an optional dependency is needed but not installed."""


class AttentionUnavailableError(RuntimeError):
    """Raised when the HF model cannot return attention weights.

    This happens when the model is loaded with attn_implementation='sdpa' or
    'flash_attention_2', both of which silently return None for attention tensors.
    Load with attn_implementation='eager' to enable attention probing.
    """
