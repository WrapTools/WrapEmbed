# ingest.py

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from WrapEmbed import Embedder
from WrapEmbed.config.defaults import ChunkingConfig
from WrapEmbed.core.types import SourceText, EmbeddedChunk
from WrapEmbed.providers.registry import get_provider_class
from WrapEmbed.providers.batching import embed_texts_adaptive
from WrapEmbed.providers.budgets import default_per_chunk_cap
from WrapEmbed.chunking.safe_chunking import chunk_text_safe, tokens_len
from WrapEmbed.utils.config_helpers import provider_config_from_secrets
from WrapEmbed.utils.provider_env import api_key_env_for
from WrapEmbed.utils.db_layout import resolve_db_layout, open_chroma_store
from WrapEmbed.providers import validate_provider
from WrapEmbed.config.defaults import (
    ALLOWED_EMBED_EXTS,
    JSON_EXT,
)

from WrapEmit import status, info, error, progress_iter

@dataclass(frozen=True, slots=True)
class IngestItemResult:
    source_id: str
    file_path: str
    n_chunks: int
    skipped_empty: bool = False


@dataclass(frozen=True, slots=True)
class IngestResult:
    project: str
    collection: str
    provider: str
    persist_dir: str
    total_sources: int
    total_chunks: int
    ok: list[IngestItemResult] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)  # (file_path, error)

    def summary(self) -> str:
        return (
            f"INGEST OK: sources={self.total_sources} total_chunks={self.total_chunks}\n"
            f"provider={self.provider}  collection={self.collection}\n"
            f"persist_dir={self.persist_dir}\n"
            f"missing={len(self.missing)}  failed={len(self.failed)}"
        )


def _is_allowed_text_path(p: Path) -> bool:
    """
    Allow only known text formats for embedding.

    Note: .json is intentionally excluded for now (we warn when seen).
    """
    return p.is_file() and p.suffix.lower() in ALLOWED_EMBED_EXTS

def _versioned_source_id(source_prefix: str, stem: str, version: int) -> str:
    # Keeps your existing contract: prefix:stem@v001
    return Embedder.versioned_source_id(f"{source_prefix}:{stem}", version)


def _iter_paths(
    *,
    data_dir: Path,
    files: list[str] | None,
    glob: str | None,
    recursive: bool,
) -> list[Path]:
    if files:
        return sorted(
            (data_dir / f) for f in files
            if _is_allowed_text_path(data_dir / f)
        )

    pattern = glob or "*.txt"

    if recursive:
        return sorted(
            p for p in data_dir.rglob(pattern)
            if _is_allowed_text_path(p)
        )

    return sorted(
        p for p in data_dir.glob(pattern)
        if _is_allowed_text_path(p)
    )


def ingest_texts(
    *,
    data_dir: Path,
    project: str,
    source_prefix: str | None = None,
    provider: str,
    collection: str | None = None,
    version: int = 1,
    files: list[str] | None = None,
    glob: str | None = None,
    recursive: bool = True,

    # Defaults live in library:
    persist_root: Path | None = None,
    distance_space: str = "cosine",

    # Optional overrides:
    chunking: dict[str, int] | ChunkingConfig | None = None,
    hard_max_tokens: int | None = None,
    max_items_per_request: int = 4,
    source_type: str = "text",
    encoding: str = "utf-8",
) -> IngestResult:
    """
    Opinionated ingest:
    - resolve files from (files) or (glob)
    - build source_id = {source_prefix}:{stem}@vNNN
    - delete existing chunks for the source_id (rerunnable)
    - chunk with safe_chunking (hard-capped)
    - embed in adaptive batches
    - store EmbeddedChunk with consistent metadata

    This is the "just works" path. Advanced users can still build Embedder/Store manually.
    """
    validate_provider(provider)

    status(f"Ingest starting: project={project} provider={provider}")

    layout = resolve_db_layout(
        data_dir=data_dir,
        project=project,
        collection=collection,
        persist_root=persist_root,
    )

    info(f"DB layout: persist_dir={layout.persist_dir} collection={layout.collection}")

    store = open_chroma_store(layout=layout, distance_space=distance_space)

    api_key_env = api_key_env_for(provider)

    try:
        cfg = provider_config_from_secrets(provider_name=provider, api_key_env=api_key_env)
    except Exception as e:
        error(f"Failed loading provider config for {provider} (env={api_key_env}): {e}")
        raise

    if source_prefix is None:
        source_prefix = project

    if chunking is None:
        ch = ChunkingConfig(
            target_tokens=900,
            max_tokens=1100,
            overlap_tokens=150,
            min_tokens=300,
        )
    elif isinstance(chunking, ChunkingConfig):
        ch = chunking
    else:
        # dict override
        ch = ChunkingConfig(
            target_tokens=int(chunking["target_tokens"]),
            max_tokens=int(chunking["max_tokens"]),
            overlap_tokens=int(chunking["overlap_tokens"]),
            min_tokens=int(chunking["min_tokens"]),
        )

    e = Embedder.with_provider(
        provider_config=cfg,
        store=store,
        provider_name=provider,
        chunking=ch,
    )

    provider_cls = cast(Any, get_provider_class(provider))
    provider_obj = provider_cls(cfg=e.provider_config)

    cap = hard_max_tokens if hard_max_tokens is not None else default_per_chunk_cap(provider)

    paths = _iter_paths(data_dir=data_dir, files=files, glob=glob, recursive=recursive)

    ok: list[IngestItemResult] = []
    missing: list[str] = []
    failed: list[tuple[str, str]] = []

    total_chunks = 0

    for p in progress_iter(
            paths,
            start_message="Ingesting files",
            end_message="File ingest loop complete",
    ):
        ext = p.suffix.lower()

        if ext == JSON_EXT:
            error(f"Skipping .json for embedding (intentionally disabled for now): {p}")
            continue

        if ext not in ALLOWED_EMBED_EXTS:
            info(f"Skipping non-embeddable file: {p}")
            continue

        if not p.exists():
            error(f"Missing file: {p}")
            missing.append(str(p))
            continue

        text = p.read_text(encoding=encoding, errors="replace").strip()
        if not text:
            info(f"Skipping empty file: {p}")
            ok.append(IngestItemResult(
                source_id=_versioned_source_id(source_prefix, p.stem, version),
                file_path=str(p),
                n_chunks=0,
                skipped_empty=True,
            ))
            continue

        sid = _versioned_source_id(source_prefix, p.stem, version)

        source = SourceText(
            source_id=sid,
            text=text,
            metadata={
                "project": project,
                "source_type": source_type,
                "source_path": str(p),
                "source_title": p.stem,
                "source_prefix": source_prefix,
                "embed_provider": provider,
                "embed_version": version,
            },
        )

        try:
            n = _embed_and_store_one_source(
                embedder=e,
                provider=provider_obj,
                provider_model=None,  # use provider default
                source=source,
                hard_max_tokens=cap,
                max_items_per_request=max_items_per_request,
            )
            ok.append(IngestItemResult(source_id=sid, file_path=str(p), n_chunks=n))
            total_chunks += n
        except Exception as ex:
            error(f"Ingest failed: {p} — {type(ex).__name__}: {ex}")
            failed.append((str(p), f"{type(ex).__name__}: {ex}"))

    status(f"Ingest finished: ok={len(ok)} missing={len(missing)} failed={len(failed)} total_chunks={total_chunks}")

    return IngestResult(
        project=project,
        collection=layout.collection,
        provider=provider,
        persist_dir=str(layout.persist_dir),
        total_sources=len(ok),
        total_chunks=total_chunks,
        ok=ok,
        missing=missing,
        failed=failed,
    )


def _embed_and_store_one_source(
    *,
    embedder: Embedder,
    provider,
    provider_model: str | None,
    source: SourceText,
    hard_max_tokens: int,
    max_items_per_request: int,
) -> int:
    # rerunnable: delete old chunks for this source_id
    embedder.store.delete_where({"source_id": source.source_id})

    info(f"Embedding source: {source.source_id}")

    ch = embedder.chunking
    texts = chunk_text_safe(
        source.text,
        target_tokens=ch.target_tokens,
        max_tokens=ch.max_tokens,
        overlap_tokens=ch.overlap_tokens,
        min_tokens=ch.min_tokens,
        hard_max_tokens=hard_max_tokens,
    )
    if not texts:
        return 0

    base_md = dict(source.metadata or {})
    base_md["source_id"] = source.source_id
    base_md["embed_model"] = provider_model or "(provider default)"

    chunk_ids: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for idx, t in enumerate(texts):
        cid = f"{source.source_id}:chunk_{idx}"
        md = dict(base_md)
        md["chunk_index"] = idx
        md["chunk_tokens_est"] = tokens_len(t)
        chunk_ids.append(cid)
        metadatas.append(md)

    vectors = embed_texts_adaptive(
        provider,
        texts,
        model=provider_model,
        max_items_per_request=max_items_per_request,
    )
    if vectors is None:
        raise RuntimeError("embed_texts_adaptive returned None")

    if len(vectors) != len(texts):
        raise RuntimeError(f"Embedding count mismatch: got {len(vectors)} for {len(texts)} chunks")

    embedded = [
        EmbeddedChunk(
            id=chunk_ids[i],
            embedding=vectors[i],
            text=texts[i],
            metadata=metadatas[i],
        )
        for i in range(len(texts))
    ]
    embedder.store.add(embedded)
    return len(embedded)