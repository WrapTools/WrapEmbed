# batching/batching.py

import json
from .provider_base import EmbeddingsProvider

def _is_venice_token_limit_error(exc: Exception) -> bool:
    s = str(exc)
    return "maximum token limit of 8192" in s or '"Input text exceeds the maximum token limit' in s


def embed_texts_adaptive(
    provider: EmbeddingsProvider,
    texts: list[str],
    *,
    model: str | None,
    max_items_per_request: int = 64,
) -> list[list[float]]:
    """
    Robust request batching:
    - Start with coarse batches (max_items_per_request)
    - On Venice token-limit errors, recursively bisect until it fits
    """
    if not texts:
        return []

    out: list[list[float]] = []

    # work queue of slices [a:b)
    q: list[tuple[int, int]] = []
    n = len(texts)
    i = 0
    while i < n:
        j = min(n, i + max_items_per_request)
        q.append((i, j))
        i = j

    while q:
        a, b = q.pop(0)
        batch = texts[a:b]
        try:
            out.extend(provider.embed_texts(batch, model=model))
            continue
        except RuntimeError as e:
            if _is_venice_token_limit_error(e) and (b - a) > 1:
                mid = a + (b - a) // 2
                q.insert(0, (mid, b))
                q.insert(0, (a, mid))
                continue

            debug = {
                "failed_slice": [a, b],
                "batch_items": (b - a),
                "max_chars_in_batch": max(len(t) for t in batch) if batch else 0,
                "sum_chars_in_batch": sum(len(t) for t in batch),
            }
            print("\nEMBED FAILED (adaptive batch diagnostics):")
            print(json.dumps(debug, indent=2))
            raise

    return out
