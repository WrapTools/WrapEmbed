# utils/providers.py

PROVIDER_OPENAI = "OpenAI"
PROVIDER_VENICE = "Venice"
PROVIDER_NAMES = [PROVIDER_OPENAI, PROVIDER_VENICE]

def validate_provider(provider: str) -> str:
    if provider not in PROVIDER_NAMES:
        raise ValueError(
            f"Invalid provider '{provider}'. Expected {PROVIDER_VENICE} or {PROVIDER_OPENAI}."
        )
    return provider
