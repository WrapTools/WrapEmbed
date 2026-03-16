# inspect.py

from pathlib import Path
from dataclasses import dataclass, field

from WrapEmbed.stores.chroma_store import ChromaStore
from WrapEmbed.utils.db_layout import resolve_db_layout, open_chroma_store

from WrapEmit import status, info, error

@dataclass(frozen=True, slots=True)
class OpenStoreResult:
    store: ChromaStore
    persist_dir: Path
    collection: str

@dataclass(frozen=True, slots=True)
class SourceSummary:
    source_id: str
    n_chunks: int
    source_type: str | None = None
    project: str | None = None
    source_title: str | None = None
    embed_provider: str | None = None
    embed_model: str | None = None
    embed_version: str | None = None
    first_chunk_ids: list[str] = field(default_factory=list)
    last_chunk_ids: list[str] = field(default_factory=list)

@dataclass(frozen=True, slots=True)
class SummarizeResult:
    summaries: dict[str, SourceSummary]
    skipped: int

def open_store(
    *,
    data_dir: Path,
    project: str,
    collection: str | None = None,
    persist_root: Path | None = None,
    distance_space: str = "cosine",
) -> OpenStoreResult:
    """
    Public, stable way to open a persisted Chroma store, matching ingest/query DB layout.

    Defaults:
    - collection defaults to project
    - persist_root defaults to data_dir.parent / "_vectordb"
    - persist_dir = persist_root / project / "chroma"
    """

    status(f"Resolving DB layout: project={project} collection={collection or '(default)'}")
    layout = resolve_db_layout(
        data_dir=data_dir,
        project=project,
        collection=collection,
        persist_root=persist_root,
    )
    info(f"DB layout: persist_dir={layout.persist_dir} collection={layout.collection}")

    status(f"Opening store (distance_space={distance_space})")
    try:
        store = open_chroma_store(layout=layout, distance_space=distance_space)
    except Exception as e:
        error(f"Failed opening store at {layout.persist_dir}: {e}")
        raise

    info("Store open")
    return OpenStoreResult(store=store, persist_dir=layout.persist_dir, collection=layout.collection)

def split_source_id(source_id: str) -> tuple[str, str | None]:
    if "@v" in source_id:
        base, v = source_id.rsplit("@v", 1)
        return base, f"v{v}"
    return source_id, None


def summarize_sources(
    *,
    store,
    where: dict[str, object] | None = None,
    preview_first: int = 2,
    preview_last: int = 2,
    page_size: int = 500,
) -> SummarizeResult:
    chunk_counts: dict[str, int] = {}
    first_ids: dict[str, list[str]] = {}
    last_ids: dict[str, list[str]] = {}
    meta: dict[str, dict[str, object]] = {}
    skipped = 0

    status("Summarizing sources from store records")

    for cid, md in store.iter_records(where=where, page_size=page_size):
        md = md or {}
        source_id = md.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            skipped += 1
            continue

        chunk_counts[source_id] = chunk_counts.get(source_id, 0) + 1

        if preview_first > 0:
            first_ids.setdefault(source_id, [])
            if len(first_ids[source_id]) < preview_first:
                first_ids[source_id].append(cid)

        if preview_last > 0:
            last_ids.setdefault(source_id, [])
            last_ids[source_id].append(cid)
            if len(last_ids[source_id]) > preview_last:
                last_ids[source_id] = last_ids[source_id][-preview_last:]

        if source_id not in meta:
            meta[source_id] = {
                "source_type": md.get("source_type"),
                "project": md.get("project"),
                "source_title": md.get("source_title"),
                "embed_provider": md.get("embed_provider"),
                "embed_model": md.get("embed_model"),
                "embed_version": md.get("embed_version"),
            }

    if skipped:
        info(f"Skipped {skipped} record(s) missing source_id")

    summaries: dict[str, SourceSummary] = {}
    for sid, n in chunk_counts.items():
        m = meta.get(sid, {})
        summaries[sid] = SourceSummary(
            source_id=sid,
            n_chunks=n,
            source_type=m.get("source_type") if isinstance(m.get("source_type"), str) else None,
            project=m.get("project") if isinstance(m.get("project"), str) else None,
            source_title=m.get("source_title") if isinstance(m.get("source_title"), str) else None,
            embed_provider=m.get("embed_provider") if isinstance(m.get("embed_provider"), str) else None,
            embed_model=m.get("embed_model") if isinstance(m.get("embed_model"), str) else None,
            embed_version=str(m.get("embed_version")) if m.get("embed_version") is not None else None,
            first_chunk_ids=first_ids.get(sid, []),
            last_chunk_ids=last_ids.get(sid, []),
        )

    info(f"Summaries built: sources={len(chunk_counts)}\n")

    return SummarizeResult(
        summaries=summaries,
        skipped=skipped,
    )

@dataclass(frozen=True, slots=True)
class BaseSourceSummary:
    base_id: str
    versions: set[str]
    total_chunks: int


def summarize_base_sources(
    source_summaries: dict[str, SourceSummary],
) -> dict[str, BaseSourceSummary]:
    agg: dict[str, tuple[set[str], int]] = {}
    for sid, s in source_summaries.items():
        base, ver = split_source_id(sid)
        versions, chunks = agg.get(base, (set(), 0))
        if ver:
            versions.add(ver)
        agg[base] = (versions, chunks + s.n_chunks)

    return {
        base: BaseSourceSummary(base_id=base, versions=vers, total_chunks=chunks)
        for base, (vers, chunks) in agg.items()
    }