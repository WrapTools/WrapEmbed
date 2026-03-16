# providers/registry.py

from typing import Type

from .provider_base import EmbeddingsProvider
from .openai_embeddings import OpenAIEmbeddingsProvider
from .venice_embeddings import VeniceEmbeddingsProvider
from .providers import PROVIDER_OPENAI, PROVIDER_VENICE

PROVIDER_CLASSES: dict[str, Type[EmbeddingsProvider]] = {
    PROVIDER_OPENAI: OpenAIEmbeddingsProvider,
    PROVIDER_VENICE: VeniceEmbeddingsProvider,
}

def get_provider_class(name: str) -> Type[EmbeddingsProvider]:
    key = (name or "").strip()
    if key not in PROVIDER_CLASSES:
        raise KeyError(f"Unknown provider '{name}'. Valid: {sorted(PROVIDER_CLASSES)}")
    return PROVIDER_CLASSES[key]

