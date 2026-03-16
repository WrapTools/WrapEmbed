"""
WrapEmbed public API.

Keep this file small and stable.
Internal modules may change; imports from this file should not.
"""

from .version import __version__

from .core.provider_config import ProviderConfig
from .stores.chroma_store import ChromaStore
from .embedders.embedder import Embedder
from .ingest import ingest_texts
from .query import open_embedder, query_context
from .schema_inspect import open_store, summarize_sources


__all__ = [
    "Embedder",
    "ChromaStore",
    "ProviderConfig",
    "ingest_texts",
    "open_embedder",
    "query_context",
    "open_store",
    "summarize_sources",
    "__version__",
]
