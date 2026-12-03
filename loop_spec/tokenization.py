"""Normalize a single prompt to integer IDs across tokenizer API versions."""

from collections.abc import Mapping
from numbers import Integral


def token_ids(encoded, *, vocab_size=None):
    if isinstance(encoded, Mapping):
        if "input_ids" not in encoded:
            raise ValueError("Tokenizer mapping has no input_ids")
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if not isinstance(encoded, (list, tuple)):
        raise TypeError("Expected a single sequence of integer token IDs")
    if len(encoded) == 1 and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    if not encoded:
        raise ValueError("Prompt token IDs must be nonempty")
    if any(
        isinstance(value, bool) or not isinstance(value, Integral) for value in encoded
    ):
        raise TypeError(
            "Token IDs must be integers; strings and batched prompts are invalid"
        )
    ids = [int(value) for value in encoded]
    if any(
        value < 0 or (vocab_size is not None and value >= vocab_size) for value in ids
    ):
        raise ValueError("Token ID outside the model vocabulary")
    return ids


def encode_prompt(tokenizer, row, *, vocab_size=None):
    if row.get("format", "chat") == "raw" and not row.get("messages"):
        encoded = tokenizer.encode(row["prompt"], add_special_tokens=True)
    else:
        messages = row.get("messages") or [{"role": "user", "content": row["prompt"]}]
        encoded = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
    # Some tokenizer wrappers still return BatchEncoding despite return_dict=False.
    return token_ids(encoded, vocab_size=vocab_size)
