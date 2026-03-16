# utils/provider_env.py

from WrapEmbed.providers import PROVIDER_VENICE, PROVIDER_OPENAI

def api_key_env_for(provider: str) -> str:
    if provider == PROVIDER_VENICE:
        return "VENICE_API_KEY"
    if provider == PROVIDER_OPENAI:
        return "OPENAI_API_KEY"
    raise ValueError(f"Invalid provider '{provider}'")
