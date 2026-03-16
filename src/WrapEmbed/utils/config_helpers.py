# utils/config_helpers.py

from WrapEmbed.core.provider_config import ProviderConfig
from WrapEmbed.utils.secret_loader import load_secret
from WrapEmbed.providers.defaults import (
    DEFAULT_EMBEDDING_MODELS,
    DEFAULT_BASE_URLS,
)


def provider_config_from_secrets(
    *,
    provider_name: str,
    api_key_env: str,
    default_model: str | None = None,
    base_url: str | None = None,
) -> ProviderConfig:
    api_key = load_secret(api_key_env)
    if not api_key:
        raise ValueError(f"Missing required secret: {api_key_env}")

    key = (provider_name or "").strip().lower()
    if not key:
        raise ValueError("provider_name is required")

    use_model = default_model or DEFAULT_EMBEDDING_MODELS.get(key)
    if not use_model:
        raise ValueError(
            f"No default embedding model known for provider '{provider_name}'"
        )

    use_base_url = base_url or DEFAULT_BASE_URLS.get(key)

    return ProviderConfig(
        name=key,
        api_key=api_key,
        default_model=use_model,
        base_url=use_base_url,
    )
