# providers/provider_base.py

from dataclasses import dataclass
from typing import Protocol

from WrapEmbed.core.provider_config import ProviderConfig

class EmbeddingsProvider(Protocol):
    """
    Minimal provider interface: texts -> vectors.
    Provider does NOT know about chunk IDs, Chroma, or file formats.
    """

    def embed_texts(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        ...


@dataclass(slots=True)
class ProviderBase(EmbeddingsProvider):
    """
    Shared base for providers (requests-first).
    """
    cfg: ProviderConfig

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
