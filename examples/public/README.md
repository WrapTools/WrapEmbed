# WrapEmbed Examples

These scripts demonstrate common workflows when using WrapEmbed.

Examples included:

build_db_helpers.py
    Minimal example showing how to ingest text files into a vector database.

query_db_helpers.py
    Example showing how to run semantic queries and retrieve context.

store_info_helpers.py
    Utility script for inspecting stored sources and chunk statistics.

e2e_all_in_one.py
    Full end-to-end demonstration of chunking, ingestion, replacement,
    querying, and grouped retrieval.

Environment setup:

Copy `.env_template` to `.env` and add your API keys.

Runtime data created by these examples will be written to local directories
and is not included in the repository.