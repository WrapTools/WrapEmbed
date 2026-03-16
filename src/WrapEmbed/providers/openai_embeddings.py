# providers/openai_embeddings.py

from typing import Any

import requests

from .provider_base import ProviderBase


class OpenAIEmbeddingsProvider(ProviderBase):
    """
    OpenAI embeddings via requests (no openai SDK).

    Uses: POST {base_url}/v1/embeddings
    """

    def embed_texts(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        if not texts:
            return []

        use_model = model or self.cfg.get_model()
        base_url = (self.cfg.base_url or "https://api.openai.com").rstrip("/")
        url = f"{base_url}/v1/embeddings"

        payload: dict[str, Any] = {
            "model": use_model,
            "input": texts,
            "encoding_format": "float",
        }

        resp = requests.post(url, headers=self._auth_headers(), json=payload, timeout=60)
        # If OpenAI returns an error, this raises and we can surface resp.text
        if resp.status_code >= 400:
            raise RuntimeError(f"OpenAI embeddings error {resp.status_code}: {resp.text}")

        data = resp.json()
        items = data.get("data", [])
        # Ensure correct order by 'index'
        items.sort(key=lambda x: x.get("index", 0))

        vectors: list[list[float]] = []
        for item in items:
            emb = item.get("embedding")
            if not isinstance(emb, list):
                raise RuntimeError(f"OpenAI embeddings response missing 'embedding': {item}")
            vectors.append(emb)

        if len(vectors) != len(texts):
            raise RuntimeError(
                f"OpenAI embeddings count mismatch: got {len(vectors)} vectors for {len(texts)} inputs"
            )

        return vectors
