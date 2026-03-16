# core/types.py

from dataclasses import dataclass
from typing import Any


Metadata = dict[str, Any]


@dataclass(frozen=True, slots=True)
class Chunk:
    """
    A chunk of text produced by chunking.

    - id: stable unique id for the chunk (you control the scheme)
    - text: chunk text to embed and store
    - metadata: provenance fields (source_id, doc_id, chunk_index, etc.)
    """
    id: str
    text: str
    metadata: Metadata


@dataclass(frozen=True, slots=True)
class EmbeddedChunk:
    """
    A chunk paired with its embedding vector.
    """
    id: str
    embedding: list[float]
    text: str
    metadata: Metadata

@dataclass(frozen=True, slots=True)
class SourceText:
    source_id: str
    text: str
    metadata: Metadata



@dataclass(frozen=True, slots=True)
class QueryHit:
    id: str
    text: str
    metadata: Metadata
    distance: float


@dataclass(frozen=True, slots=True)
class AddResult:
    """
    Summary of an add operation (typically one source/document).
    """
    source_id: str
    n_chunks: int
    ids: list[str]
