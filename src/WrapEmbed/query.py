# query.py

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from WrapEmit import status, info, error

from WrapEmbed import Embedder
from WrapEmbed.utils.config_helpers import provider_config_from_secrets
from WrapEmbed.utils.provider_env import api_key_env_for
from WrapEmbed.utils.db_layout import resolve_db_layout, open_chroma_store
from WrapEmbed.providers import validate_provider

from WrapEmbed.retrieval import (
    build_context_payload_from_grouped,
    filter_hits_by_distance_band,
    filter_hits_by_passage_terms,
    filter_hits_by_key_phrases,
)


@dataclass(frozen=True, slots=True)
class OpenResult:
    embedder: Embedder
    persist_dir: Path
    collection: str
    provider: str

@dataclass(frozen=True, slots=True)
class QueryResult:
    query: str
    context_text: str
    citations: list[dict[str, Any]]
    raw_sources: int
    raw_hits: int
    filtered_sources: int
    filtered_hits: int
    best_overall: float | None

def open_embedder(
    *,
    data_dir: Path,
    project: str,
    provider: str,
    collection: str | None = None,

    # must match ingest defaults
    persist_root: Path | None = None,
    distance_space: str = "cosine",
) -> OpenResult:
    """
    Public, stable way to open a persisted embedding DB, matching ingest_texts defaults.
    """
    status(f"Opening embedder: project={project} provider={provider} collection={collection or '(default)'}")
    validate_provider(provider)
    layout = resolve_db_layout(
        data_dir=data_dir,
        project=project,
        collection=collection,
        persist_root=persist_root,
    )
    info(f"DB layout: persist_dir={layout.persist_dir} collection={layout.collection}")

    status(f"Opening store (distance_space={distance_space})")
    store = open_chroma_store(layout=layout, distance_space=distance_space)

    api_key_env = api_key_env_for(provider)
    # cfg = provider_config_from_secrets(provider_name=provider, api_key_env=api_key_env)

    try:
        cfg = provider_config_from_secrets(provider_name=provider, api_key_env=api_key_env)
    except Exception as e:
        error(f"Failed loading provider config for {provider} (env={api_key_env}): {e}")
        raise

    e = Embedder.with_provider(
        provider_config=cfg,
        store=store,
        provider_name=provider,
    )

    info(f"Embedder ready: provider={provider} persist_dir={layout.persist_dir}")

    return OpenResult(
        embedder=e,
        persist_dir=layout.persist_dir,
        collection=layout.collection,
        provider=provider,
    )

def query_context(
    *,
    embedder,
    query: str,
    where: dict[str, object] | None = None,
    k_sources: int = 5,
    per_source_k: int = 2,

    # pipeline defaults (your “standard”)
    band: float = 0.15,
    per_source_keep: int = 3,
    max_sources: int = 8,
    min_phrase_hits: int = 1,

    # context payload sizing
    max_context_tokens: int = 2500,
    reserve_tokens: int = 400,

    debug: bool = False,
) -> QueryResult:
    q = query.strip()
    if not q:
        info("Empty query; returning no results")
        return QueryResult(
            query=query,
            context_text="",
            citations=[],
            raw_sources=0,
            raw_hits=0,
            filtered_sources=0,
            filtered_hits=0,
            best_overall=None,
        )

    status(f"Querying embeddings: k_sources={k_sources} per_source_k={per_source_k}")
    grouped_raw = embedder.query_grouped(
        text=q,
        k_sources=k_sources,
        per_source_k=per_source_k,
        where=where,
    )
    info(f"Raw results: sources={len(grouped_raw)} hits={sum(len(hs) for hs in grouped_raw.values())}")

    # broad gate
    grouped = filter_hits_by_distance_band(
        grouped_raw,
        per_source_keep=per_source_keep,
        max_sources=max_sources,
        band=band,
    )

    # tight episode coherence gate + fallback
    grouped_terms = filter_hits_by_passage_terms(grouped, passage=q, debug=debug)
    grouped = grouped_terms or grouped

    # key phrase gate + fallback
    grouped_phrase = filter_hits_by_key_phrases(grouped, passage=q, min_phrase_hits=min_phrase_hits)
    grouped = grouped_phrase or grouped

    context_text, citations = build_context_payload_from_grouped(
        grouped,
        max_context_tokens=max_context_tokens,
        reserve_tokens=reserve_tokens,
    )

    raw_hits = sum(len(hs) for hs in grouped_raw.values())
    flt_hits = sum(len(hs) for hs in grouped.values())
    best = None
    if raw_hits:
        best = min(h.distance for hs in grouped_raw.values() for h in hs)

    info(f"Context built: citations={len(citations)} best_overall={best}")

    return QueryResult(
        query=q,
        context_text=context_text,
        citations=citations,
        raw_sources=len(grouped_raw),
        raw_hits=raw_hits,
        filtered_sources=len(grouped),
        filtered_hits=flt_hits,
        best_overall=best,
    )
