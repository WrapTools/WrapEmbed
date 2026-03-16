# embedders/embedder.py

from dataclasses import dataclass
from typing import Any, cast

from WrapEmbed.core.provider_config import ProviderConfig
from WrapEmbed.core.types import AddResult, EmbeddedChunk
from WrapEmbed.providers.registry import get_provider_class
from WrapEmbed.stores.chroma_store import ChromaStore
from WrapEmbed.chunking.chunking import chunk_text

from WrapEmbed.core.types import QueryHit
from WrapEmbed.config.defaults import ChunkingConfig
from WrapEmbed.core.types import SourceText
from WrapEmbed.chunking.safe_chunking import chunk_text_safe, tokens_len
from WrapEmbed.providers.batching import embed_texts_adaptive
from WrapEmbed.providers.budgets import default_per_chunk_cap
from WrapEmbed.providers import PROVIDER_VENICE, PROVIDER_OPENAI

@dataclass(slots=True)
class Embedder:
    """
    Orchestrates chunk -> embed -> store.

    Provider-first, store-backed by default.
    """
    provider_config: ProviderConfig
    store: Any
    provider_name: str = PROVIDER_VENICE

    chunking: ChunkingConfig = ChunkingConfig()

    def add_text(
        self,
        *,
        source_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> AddResult:

        # ---- input validation first ----
        if "source_id" in (metadata or {}) and (metadata or {}).get("source_id") != source_id:
            raise ValueError("metadata['source_id'] conflicts with source_id argument")

        # ---- state validation ----
        if self.store.exists_where({"source_id": source_id}):
            raise ValueError(
                f"source_id '{source_id}' already exists in store. Use replace_text() to overwrite."
            )

        base_md = dict(metadata or {})
        base_md["source_id"] = source_id

        chunks = chunk_text(
            doc_id=source_id,
            text=text,
            base_metadata=base_md,
            target_tokens=self.chunking.target_tokens,
            max_tokens=self.chunking.max_tokens,
            overlap_tokens=self.chunking.overlap_tokens,
            min_tokens=self.chunking.min_tokens,

        )

        if not chunks:
            return AddResult(source_id=source_id, n_chunks=0, ids=[])

        provider_cls = cast(Any, get_provider_class(self.provider_name))
        provider = provider_cls(self.provider_config)

        vectors = provider.embed_texts([c.text for c in chunks], model=model)

        embedded = [
            EmbeddedChunk(
                id=chunks[i].id,
                embedding=vectors[i],
                text=chunks[i].text,
                metadata=chunks[i].metadata,
            )
            for i in range(len(chunks))
        ]

        self.store.add(embedded)

        return AddResult(
            source_id=source_id,
            n_chunks=len(chunks),
            ids=[c.id for c in chunks],
        )

    def add_texts(self, items: list[SourceText], *, model: str | None = None) -> list[AddResult]:
        results: list[AddResult] = []
        for it in items:
            results.append(
                self.add_text(
                    source_id=it.source_id,
                    text=it.text,
                    metadata=it.metadata,
                    model=model,
                )
            )
        return results

    def replace_texts(self, items: list[SourceText], *, model: str | None = None) -> list[AddResult]:
        results: list[AddResult] = []
        for it in items:
            results.append(
                self.replace_text(
                    source_id=it.source_id,
                    text=it.text,
                    metadata=it.metadata,
                    model=model,
                )
            )
        return results

    @staticmethod
    def versioned_source_id(base_source_id: str, version: int) -> str:
        return f"{base_source_id}@v{version:03d}"

    def query(
            self,
            *,
            text: str,
            k: int = 10,
            where: dict[str, Any] | None = None,
            model: str | None = None,
    ) -> list[QueryHit]:
        provider_cls = cast(Any, get_provider_class(self.provider_name))
        provider = provider_cls(self.provider_config)

        qvec = provider.embed_texts([text], model=model)[0]
        return self.store.query(qvec, k=k, where=where)

    def query_sources(
        self,
        *,
        text: str,
        k_sources: int = 10,
        per_source_k: int = 5,
        where: dict[str, Any] | None = None,
        model: str | None = None,
    ):
        # Pull more than we need so we can dedupe by source_id
        hits = self.query(text=text, k=max(k_sources * per_source_k, k_sources), where=where, model=model)

        best_by_source: dict[str, Any] = {}
        for h in hits:
            sid = (h.metadata or {}).get("source_id")
            if not sid:
                continue
            prev = best_by_source.get(sid)
            if prev is None or h.distance < prev.distance:  # distance: lower is better
                best_by_source[sid] = h

        # Sort by distance, return the best chunk per source
        best = sorted(best_by_source.values(), key=lambda x: x.distance)
        return best[:k_sources]

    def query_grouped(
        self,
        *,
        text: str,
        k_sources: int = 10,
        per_source_k: int = 3,
        fetch_k: int | None = None,
        where: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> dict[str, list[QueryHit]]:
        """
        Query and return top chunks grouped by source_id.

        - k_sources: how many distinct sources to return
        - per_source_k: how many chunks per source
        - fetch_k: how many total hits to pull before grouping (default: k_sources*per_source_k*4)
        """
        if fetch_k is None:
            fetch_k = max(k_sources * per_source_k * 4, k_sources * per_source_k)

        hits = self.query(text=text, k=fetch_k, where=where, model=model)

        grouped: dict[str, list[QueryHit]] = {}
        for h in hits:
            source_id = (h.metadata or {}).get("source_id")
            if not source_id:
                continue
            grouped.setdefault(source_id, []).append(h)

        for source_id in list(grouped.keys()):
            grouped[source_id].sort(key=lambda x: x.distance)
            grouped[source_id] = grouped[source_id][:per_source_k]

        ranked_sources = sorted(
            grouped.keys(),
            key=lambda _: grouped[_][0].distance,
        )

        out: dict[str, list[QueryHit]] = {}
        for sid_key in ranked_sources[:k_sources]:
            out[sid_key] = grouped[sid_key]

        return out


    @classmethod
    def with_provider(
            cls,
            *,
            provider_config: ProviderConfig,
            store: ChromaStore,
            provider_name: str = "venice",
            chunking: ChunkingConfig | None = None,
    ) -> "Embedder":
        return cls(
            provider_name=provider_name,
            provider_config=provider_config,
            store=store,
            chunking=chunking or ChunkingConfig(),
        )

    def replace_text(
        self,
        *,
        source_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> AddResult:
        # Delete prior chunks for this source, then add fresh.
        self.store.delete_where({"source_id": source_id})
        return self.add_text(source_id=source_id, text=text, metadata=metadata, model=model)

    def replace_source_safe(
            self,
            *,
            source: SourceText,
            hard_max_tokens: int | None = None,
            model: str | None = None,
            max_items_per_request: int = 64,
    ) -> AddResult:
        """
        Replace (overwrite) a source using safe chunking + adaptive embedding batching.

        - safe chunking enforces a hard token cap per chunk
        - adaptive batching bisects on request-size/token-limit failures
        """
        if not source.source_id:
            raise ValueError("source.source_id is required")

        # Enforce metadata guardrails (same rule as add/replace)
        if source.metadata and "source_id" in source.metadata and source.metadata["source_id"] != source.source_id:
            raise ValueError("metadata['source_id'] conflicts with source_id argument")

        # Delete existing
        self.store.delete_where({"source_id": source.source_id})

        # Choose hard cap
        cap = hard_max_tokens
        if cap is None:
            cap = default_per_chunk_cap(self.provider_name)

        # Safe chunk into plain texts
        texts = chunk_text_safe(
            source.text,
            target_tokens=self.chunking.target_tokens,
            max_tokens=self.chunking.max_tokens,
            overlap_tokens=self.chunking.overlap_tokens,
            min_tokens=self.chunking.min_tokens,
            hard_max_tokens=cap,
        )

        if not texts:
            return AddResult(source_id=source.source_id, n_chunks=0, ids=[])

        # Provider instance (Embedder does not store provider on self)
        provider_cls = cast(Any, get_provider_class(self.provider_name))
        provider = provider_cls(self.provider_config)

        use_model = model or self.provider_config.get_model()

        # Embed (adaptive batching)
        vectors = embed_texts_adaptive(
            provider,
            texts,
            model=use_model,
            max_items_per_request=max_items_per_request,
        )

        # Build EmbeddedChunk records
        base_md = dict(source.metadata or {})
        base_md["source_id"] = source.source_id  # canonical

        embedded: list[EmbeddedChunk] = []
        ids: list[str] = []

        for i, (t, v) in enumerate(zip(texts, vectors, strict=True)):
            cid = f"{source.source_id}:chunk_{i}"
            md = dict(base_md)
            md["chunk_index"] = i
            md["chunk_tokens_est"] = tokens_len(t)

            embedded.append(
                EmbeddedChunk(
                    id=cid,
                    embedding=v,
                    text=t,
                    metadata=md,
                )
            )
            ids.append(cid)

        self.store.add(embedded)
        return AddResult(source_id=source.source_id, n_chunks=len(embedded), ids=ids)

    def count_chunks_for_source(self, *, source_id: str) -> int:
        return len(self.store.get_ids_where({"source_id": source_id}))
