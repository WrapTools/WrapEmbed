# examples/query_db_helpers

from pathlib import Path
import sys

from WrapEmbed import open_embedder, query_context
from WrapEmbed.providers import PROVIDER_VENICE, PROVIDER_OPENAI
from WrapEmit import configure_cli

configure_cli()

# ============================================================================
# REQUIRED (minimal)
# ----------------------------------------------------------------------------
# These values are required to open the vector DB and embed queries.
# ============================================================================

# DATA_DIR = Path("../data")          # Same data_dir used during ingest
# PROJECT = "ancestor_test"           # Project name (must match ingest)
# PROVIDER = PROVIDER_VENICE

DATA_DIR = Path("/Path")          # Same data_dir used during ingest
PROJECT = "project_name"           # Project name (must match ingest)
PROVIDER = PROVIDER_VENICE

# ============================================================================
# OPTIONAL (defaults shown for clarity)
# ----------------------------------------------------------------------------
# You usually do NOT need to change these.
# ============================================================================

# COLLECTION = "ancestor_test"
COLLECTION = "collection_name"
# Defaults to PROJECT if omitted.
# Must match the collection used during ingest.

# ============================================================================
# QUERIES
# ----------------------------------------------------------------------------
# Each query is embedded and searched independently.
# Queries can be:
# - full paragraphs
# - sentences
# - questions
# - short passages you want expanded with context
# ============================================================================

QUERIES: list[str] = [
    "Query1",
    "Query2",
    "Query3",
]

# ============================================================================
# OPTIONAL: METADATA FILTERING
# ----------------------------------------------------------------------------
# Use this to restrict searches to specific subsets of the DB.
# Leave as None to search everything.
# ============================================================================

WHERE = None
# Examples:
#   {"source_type": "text"}
#   {"project": "ancestor_test"}
#   {"source_title": "Obituary"}
# ------------------------------

def main() -> None:
    opened = open_embedder(
        data_dir=DATA_DIR,
        project=PROJECT,
        provider=PROVIDER,
        collection=COLLECTION,
    )
    e = opened.embedder

    for q in QUERIES:
        r = query_context(
            embedder=e,
            query=q,
            where=WHERE,
            debug=False,
        )

        print("=" * 80)
        print("QUERY:", r.query)
        print(f"RAW: {r.raw_sources} sources, {r.raw_hits} hits")
        print(f"FILTERED: {r.filtered_sources} sources, {r.filtered_hits} hits")
        print("\nCONTEXT PAYLOAD:")
        print("-" * 80)
        print(r.context_text)
        print("-" * 80)
        print(f"Citations: {len(r.citations)}\n")

    print("DONE")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)