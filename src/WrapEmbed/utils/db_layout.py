# utils/db_layout.py

from dataclasses import dataclass
from pathlib import Path

from WrapEmbed.stores.chroma_store import ChromaStore


@dataclass(frozen=True, slots=True)
class DbLayout:
    data_dir: Path
    persist_root: Path
    persist_dir: Path
    collection: str


def resolve_db_layout(
    *,
    data_dir: Path,
    project: str,
    collection: str | None = None,
    persist_root: Path | None = None,
) -> DbLayout:
    data_dir = data_dir.expanduser().resolve()

    if collection is None:
        collection = project

    if persist_root is None:
        persist_root = data_dir.parent / "_vectordb"
    else:
        persist_root = persist_root.expanduser().resolve()

    persist_dir = (persist_root / project / "chroma").resolve()

    return DbLayout(
        data_dir=data_dir,
        persist_root=persist_root,
        persist_dir=persist_dir,
        collection=collection,
    )


def open_chroma_store(
    *,
    layout: DbLayout,
    distance_space: str = "cosine",
) -> ChromaStore:
    return ChromaStore(
        persist_dir=layout.persist_dir,
        collection_name=layout.collection,
        distance_space=distance_space,
    )