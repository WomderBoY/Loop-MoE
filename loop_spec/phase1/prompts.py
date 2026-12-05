"""Deterministic cross-domain natural prompt loading for Phase 1 experiments.

Loads natural prompts across three domains (math, code, text/dialogue) from the
committed repository prompt bank (`prompts_expanded.jsonl`) without network calls
or synthetic repeated-token pasting.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_PROMPT_CANDIDATES = (
    "configs/prompts_expanded.jsonl",
    "archive/moe-scheduling/configs/prompts_expanded.jsonl",
)

DOMAIN_ALIAS = {
    "text": "text",
    "dialogue": "text",
    "prose": "text",
    "math": "math",
    "code": "code",
}


def resolve_prompt_file(path: str | Path | None = None) -> Path:
    """Locate the committed prompt bank file."""
    if path is not None:
        p = Path(path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Prompt file not found: {p}")
    for candidate in DEFAULT_PROMPT_CANDIDATES:
        p = Path(candidate)
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"No default prompt bank found in {DEFAULT_PROMPT_CANDIDATES}"
    )


def load_phase1_prompts(
    path: str | Path | None = None,
    *,
    domains: tuple[str, ...] = ("math", "code", "text"),
    per_domain: int = 32,
    split_seed: int = 20261205,
) -> list[dict[str, Any]]:
    """Load a balanced, deterministic 3-domain natural prompt suite.

    Each returned row has:
      - `id`: stable request ID
      - `domain`: canonical domain in `{"math", "code", "text"}`
      - `prompt`: raw prompt text
      - `format`: `"chat"` for math/text (instruction-tuned models), `"raw"` for code
        completion when appropriate (consumers may adapt per model)
      - `source`: upstream benchmark name (`gsm8k`, `mbpp`, `dolly`, etc.)
      - `group`: SHA256 prompt digest
      - `calib_split`: deterministic 50/50 request-level split (`"calib"` vs `"eval"`)
        for strictly held-out E7 shedding threshold calibration.
    """
    src = resolve_prompt_file(path)
    want_domains = [DOMAIN_ALIAS.get(d, d) for d in domains]
    by_domain: dict[str, list[dict[str, Any]]] = {d: [] for d in want_domains}

    with src.open("r", encoding="utf-8") as fp:
        for line_no, raw in enumerate(fp):
            raw = raw.strip()
            if not raw:
                continue
            item = json.loads(raw)
            dom_raw = item.get("domain") or item.get("category") or "text"
            dom = DOMAIN_ALIAS.get(str(dom_raw).lower(), str(dom_raw).lower())
            if dom not in by_domain:
                continue
            if len(by_domain[dom]) >= per_domain:
                continue
            text = item.get("prompt") or item.get("text")
            if not text or not isinstance(text, str):
                continue
            req_id = str(item.get("id") or f"{dom}-{line_no:04d}")
            digest = hashlib.sha256(
                f"{split_seed}:{req_id}:{text}".encode("utf-8")
            ).hexdigest()
            calib_split = "calib" if (int(digest[:8], 16) % 2 == 0) else "eval"
            by_domain[dom].append(
                {
                    "id": req_id,
                    "domain": dom,
                    "prompt": text,
                    "format": "chat" if dom in ("math", "text") else "chat",
                    "raw_prompt": text,
                    "source": str(item.get("source", "committed")),
                    "source_id": str(item.get("source_id", line_no)),
                    "group": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "calib_split": calib_split,
                }
            )

    missing = {d: per_domain - len(rows) for d, rows in by_domain.items() if len(rows) < per_domain}
    if missing:
        raise ValueError(
            f"Prompt bank {src} has insufficient rows for per_domain={per_domain}: missing={missing}"
        )

    # Interleave domains cleanly so partial progress / batches see balanced domains.
    ordered: list[dict[str, Any]] = []
    for idx in range(per_domain):
        for dom in want_domains:
            ordered.append(by_domain[dom][idx])
    return ordered


def format_prompt_for_inkling(tokenizer: Any, row: dict[str, Any], *, vocab_size: int | None = None) -> list[int]:
    """Encode a prompt row using Inkling's native chat template safely."""
    from ..tokenization import token_ids

    prompt_text = row["prompt"]
    messages = [{"role": "user", "content": prompt_text}]
    try:
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
    except Exception:
        encoded = tokenizer.encode(prompt_text, add_special_tokens=True)
    return token_ids(encoded, vocab_size=vocab_size)


def format_prompt_for_ifm(tokenizer: Any, row: dict[str, Any], *, vocab_size: int | None = None) -> list[int]:
    """Encode a prompt row for base/completion IFM Ouro & Huginn models."""
    from ..tokenization import token_ids

    text = row["raw_prompt"]
    # xLLM Part I tokenizer accepts `(text, bos=True, eos=False)`.
    try:
        encoded = tokenizer.encode(text, bos=True, eos=False)
    except TypeError:
        encoded = tokenizer.encode(text)
    if isinstance(encoded, dict) and "input_ids" in encoded:
        encoded = encoded["input_ids"]
    return token_ids(encoded, vocab_size=vocab_size)
