# WrapEmbed

![Status](https://img.shields.io/badge/status-beta-orange)
![Python](https://img.shields.io/badge/python-3.13+-blue)
![License](https://img.shields.io/badge/license-MIT-lightgrey)
![Intended Use](https://img.shields.io/badge/intended_use-personal%20%2F%20reuse-lightgrey)

Embed, store, and retrieve text using vector embeddings — with a clean three-function interface for ingest, query, and inspection.

## Highlights
- Three focused entrypoints: ingest, query, and inspect
- Provider-agnostic — works with Venice AI or OpenAI embeddings
- Inspect stored content without an API key or embedding calls
- Insert-only and replace modes with source-level deduplication

## Overview
WrapEmbed wraps ChromaDB with a structured embedding workflow. Text is
chunked, embedded via a configured provider, and stored in a local
persistent vector store. Retrieval returns ranked chunks or deduplicated
source-level results. The inspect entrypoint lets you examine what is
stored without touching the embedding provider. Designed for use in
research, document ingestion pipelines, and retrieval-augmented
generation workflows.

## Requirements
- Python 3.13+
- A provider API key (`VENICE_API_KEY` or `OPENAI_API_KEY`)

## Installation
Requires [uv](https://github.com/astral-sh/uv).

```bash
uv sync
```

Copy `.env_template` to `.env` and fill in your key(s):

```
VENICE_API_KEY=&lt;your key&gt;
OPENAI_API_KEY=&lt;your key&gt;
```

## Quick Start

### Ingest

```python
from pathlib import Path
from WrapEmbed import ingest_texts

ingest_texts(
    texts=["Your document text here..."],
    source_ids=["doc:intro@v001"],
    metadatas=[{"project": "my_project"}],
    data_dir=Path("./my_data"),
    project="my_project",
)
```

### Query

```python
from pathlib import Path
from WrapEmbed import open_embedder, query_context

embedder = open_embedder(
    data_dir=Path("./my_data"),
    project="my_project",
)

results = query_context(
    embedder=embedder,
    text="your search query",
    k=5,
)

for hit in results:
    print(hit.id, f"dist={hit.distance:.4f}", hit.text[:120])

```

### Inspect

```python
from pathlib import Path
from WrapEmbed import open_store, summarize_sources

# Open existing store — no API key or embedding calls required
result = open_store(
    data_dir=Path("./my_data"),
    project="my_project",
)

summary = summarize_sources(store=result.store)

for source_id, s in summary.summaries.items():
    print(source_id, f"chunks={s.n_chunks}", f"model={s.embed_model}")

```
```python
from pathlib import Path
from WrapEmbed import ChromaStore, Embedder

# Open existing store — no API key or embedding calls required
store = ChromaStore(persist_dir=Path("./_my_db"), collection_name="my_collection")
e = Embedder(store=store)

print("Total chunks:", store.count())
print("IDs for source:", store.get_ids_where({"source_id": "doc:intro@v001"}))
print("Chunks for source:", e.count_chunks_for_source(source_id="doc:intro@v001"))
```

## Examples
See the [`examples/public/`](./examples/public/) directory:

| File | What it demonstrates |
|-----|----------------------|
| `examples/public/e2e_all_in_one.py` | Full ingest, replace, batch, query, and inspect workflow |
| `examples/public/build_db_helpers.py` | Minimal example for ingesting text files into a vector database |
| `examples/public/query_db_helpers.py` | Running semantic queries and generating a context payload |
| `examples/public/store_info_helpers.py` | Inspecting stored sources, chunk counts, and database structure |

These scripts show common WrapEmbed workflows and can be run independently.

## Dependencies

| Library | Purpose |
|---------|---------|
| [WrapEmit](../WrapEmit) | Runtime event emission and logging |
| `chromadb` | Local persistent vector store |
| `tiktoken` | Token counting for chunking |
| `tokenizers` | Tokenizer support |
| `requests` | HTTP calls to embedding providers |

## Intended Audience
Built for personal use across a growing collection of Python
projects and experiments. Shared publicly as-is — functional
and reused regularly, but not hardened or reviewed for
general-purpose production use.

No guarantees, but feel free to use, fork, or adapt it.
Feedback welcome.

## Version History
See [CHANGELOG](./CHANGELOG.md).

## License
See [LICENSE](./LICENSE).


