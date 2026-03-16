# stores/chroma_store.py

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb

from WrapEmbed.core.types import EmbeddedChunk, QueryHit


@dataclass()
class ChromaStore:
    """
    Persistent Chroma-backed vector store.

    Store-only:
    - Does NOT generate embeddings
    - Accepts EmbeddedChunk records
    """
    persist_dir: Path
    collection_name: str
    distance_space: str = "cosine"

    # Internal fields (must be declared when using slots)
    _client: chromadb.ClientAPI = field(init=False, repr=False)
    _collection: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.persist_dir = Path(self.persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        if len(self.collection_name) < 3:
            raise ValueError("collection_name must be at least 3 characters (Chroma requirement)")

        if self.distance_space not in {"cosine", "l2", "ip"}:
            raise ValueError("distance_space must be one of: cosine, l2, ip")

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": self.distance_space},
        )

    def add(self, chunks: list[EmbeddedChunk]) -> None:
        if not chunks:
            return

        self._collection.add(
            ids=[c.id for c in chunks],
            embeddings=[c.embedding for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )

    def query(
        self,
        embedding: list[float],
        *,
        k: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[QueryHit]:
        res = self._collection.query(
            query_embeddings=[embedding],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        hits: list[QueryHit] = []
        for i in range(len(ids)):
            hits.append(
                QueryHit(
                    id=ids[i],
                    text=docs[i],
                    metadata=metas[i] or {},
                    distance=float(dists[i]),
                )
            )

        return hits

    def delete_where(self, where: dict[str, Any]) -> None:
        """
        Delete all items matching a metadata filter.
        Example: {"source_id": "bio:harvey:notes_001"}
        """
        self._collection.delete(where=where)

    def exists_where(self, where: dict[str, Any]) -> bool:
        return bool(self.get_ids_where(where))

    def count(self) -> int:
        return int(self._collection.count())

    def get_ids_where(self, where: dict[str, Any]) -> list[str]:
        """
        Return IDs matching a metadata filter.
        """
        res = self._collection.get(where=where, include=[])
        return res.get("ids") or []

    def iter_records(
            self,
            *,
            where: dict[str, Any] | None = None,
            page_size: int = 500,
            include_documents: bool = False,
    ):
        """
        Iterate over all records in the collection with pagination.

        Yields tuples: (id, metadata[, text])
        """
        offset = 0
        include = ["metadatas"]
        if include_documents:
            include.append("documents")

        while True:
            res = self._collection.get(
                where=where,
                limit=page_size,
                offset=offset,
                include=include,
            )

            ids = res.get("ids") or []
            metas = res.get("metadatas") or []
            docs = res.get("documents") or []

            if not ids:
                break

            for i, cid in enumerate(ids):
                if include_documents:
                    yield cid, (metas[i] or {}), docs[i]
                else:
                    yield cid, (metas[i] or {})

            offset += len(ids)
