# providers/defaults.py

DEFAULT_EMBEDDING_MODELS = {
    "openai": "text-embedding-3-small",
    "venice": "text-embedding-bge-m3",
}

DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com",
    "venice": "https://api.venice.ai/api/v1",
}

PROVIDER_HARD_TOKEN_LIMITS = {"venice": 8192,
                             }

DEFAULT_SAFETY_FACTOR = 0.85
