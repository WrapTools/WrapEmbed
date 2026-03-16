# providers/budgets.py

from .defaults import PROVIDER_HARD_TOKEN_LIMITS, DEFAULT_SAFETY_FACTOR

def default_per_chunk_cap(provider: str) -> int:
    key = (provider or "").strip().lower()
    hard = PROVIDER_HARD_TOKEN_LIMITS.get(key)
    if not hard:
        return 1100  # fallback conservative
    return int(hard * DEFAULT_SAFETY_FACTOR)
