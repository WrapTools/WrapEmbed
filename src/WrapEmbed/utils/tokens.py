# utils/tokens.py

from __future__ import annotations

import logging
import tiktoken

logger = logging.getLogger(__name__)

CANONICAL_TOKEN_MODEL = "gpt-3.5-turbo"


def _encoding_for_model(model: str) -> tiktoken.Encoding:
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        logger.error(
            f"Model '{model}' not found. Using '{CANONICAL_TOKEN_MODEL}' encoding as a fallback."
        )
        return tiktoken.encoding_for_model(CANONICAL_TOKEN_MODEL)


def count_tokens(text: str, *, model: str = CANONICAL_TOKEN_MODEL) -> int:
    enc = _encoding_for_model(model)
    return len(enc.encode(text or ""))


def est_tokens(text: str) -> int:
    """
    No-dependency-ish fast estimate. Keep this for cheap heuristics.
    """
    n = len(text or "")
    return max(1, (n + 3) // 4)
