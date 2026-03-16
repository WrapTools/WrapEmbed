# store_info_helpers.py

from pathlib import Path
from typing import Any

from WrapEmbed.schema_inspect import open_store, summarize_sources, summarize_base_sources

from WrapEmit import configure_cli
configure_cli()

# ------------------------------
# Simple data holder for display
# ------------------------------
def format_chunk_ids(*, first: list[str], last: list[str], total: int) -> str:
    # If preview is disabled
    if not first and not last:
        return "(preview disabled)"

    # If we have no chunks, be explicit
    if total <= 0:
        return "(empty)"

    # If we only want one side, show one side + omitted count
    if not last:
        shown = min(len(first), total)
        omitted = max(0, total - shown)
        if omitted:
            return f"{', '.join(first[:shown])} … (+{omitted} more)"
        return ", ".join(first[:shown])

    if not first:
        shown = min(len(last), total)
        omitted = max(0, total - shown)
        if omitted:
            return f"(+{omitted} more) … {', '.join(last[-shown:])}"
        return ", ".join(last[-shown:])

    # Normal case: show first + last, with omitted count if needed
    if total <= len(first):
        return ", ".join(first[:total])

    if total <= len(first) + len(last):
        return ", ".join(first + [cid for cid in last if cid not in first])

    omitted = total - (len(first) + len(last))
    return f"{', '.join(first)} … (+{omitted} more) … {', '.join(last)}"

def main() -> None:
    # ============================================================================
    # REQUIRED (minimal)
    # ----------------------------------------------------------------------------
    # These values must match the ingest/query configuration.
    # No API key is required for inspection.
    # ============================================================================

    DATA_DIR = Path("../data")  # Same data_dir used during ingest
    PROJECT = "Project_Name"  # Project name (used to locate DB)

    # ============================================================================
    # OPTIONAL (defaults shown for clarity)
    # ----------------------------------------------------------------------------
    # You usually do NOT need to change these.
    # ============================================================================

    COLLECTION = "collection_name"
    # Defaults to PROJECT if omitted.
    # Must match the collection used during ingest.

    DISTANCE_SPACE = "cosine"
    # Distance metric used when the DB was created.
    # Only change if you explicitly used a non-default distance.

    # ============================================================================
    # OPTIONAL: FILTERING & DISPLAY CONTROLS
    # ----------------------------------------------------------------------------
    # These affect ONLY how information is displayed.
    # They do NOT modify the database.
    # ============================================================================

    PROJECT_NAME = "Project_Name"
    # Optional metadata filter.
    # Set to None to show all sources across projects.

    PAGE_SIZE = 500
    # Pagination size when scanning the DB (performance only).

    SHOW_FIRST = 2
    SHOW_LAST = 2
    # Number of chunk IDs to preview from the start/end of each source.
    # Set to 0 to disable previews.

    SORT_BY_CHUNKS = True
    # True  → sort sources by chunk count (descending)
    # False → sort by source_id (lexical)

    # Sanity guards (do not edit)
    SHOW_FIRST = max(0, SHOW_FIRST)
    SHOW_LAST = max(0, SHOW_LAST)

    # ============================================================================

    opened = open_store(
        data_dir=DATA_DIR,
        project=PROJECT,
        collection=COLLECTION,
        distance_space=DISTANCE_SPACE,
    )
    store = opened.store
    persist_dir = opened.persist_dir

    print("OPEN DB")
    print("  persist_dir :", persist_dir)
    print("  collection  :", opened.collection)
    print("  project     :", PROJECT_NAME)
    print()

    where: dict[str, Any] | None = {"project": PROJECT_NAME} if PROJECT_NAME else None

    res = summarize_sources(
        store=store,
        where=where,
        preview_first=SHOW_FIRST,
        preview_last=SHOW_LAST,
        page_size=PAGE_SIZE,
    )

    summaries = res.summaries

    if res.skipped:
        print(f"NOTE: skipped {res.skipped} chunks missing metadata['source_id']")
        print()

    rows = list(summaries.values())
    if SORT_BY_CHUNKS:
        rows.sort(key=lambda r: (-r.n_chunks, r.source_id))
    else:
        rows.sort(key=lambda r: r.source_id)

    print(f"SOURCES FOUND: {len(rows)}")
    print("=" * 72)

    for i, s in enumerate(rows, start=1):
        print(f"{i:>3}. source_id : {s.source_id}")
        print(f"     chunks   : {s.n_chunks}")
        print(f"     type     : {s.source_type or '-'}")
        print(f"     project  : {s.project or '-'}")
        print(f"     title    : {s.source_title or '-'}")
        print(f"     embed    : {(s.embed_provider or '-')}/{(s.embed_model or '-')}")
        print(f"     embed_v  : {s.embed_version or '-'}")
        print(
            "     chunk_id_preview:",
            format_chunk_ids(first=s.first_chunk_ids, last=s.last_chunk_ids, total=s.n_chunks),
        )
        print("-" * 72)

    base_map = summarize_base_sources(summaries)

    print("\nBASE SOURCES (version-aware)")
    print("=" * 72)

    for base_id, agg in sorted(base_map.items()):
        versions = sorted(agg.versions)
        vstr = ", ".join(versions) if versions else "-"
        status = "OK" if len(versions) <= 1 else "MULTI-VERSION"

        print(f"- {base_id}")
        print(f"    versions      : {vstr}")
        print(f"    total_chunks  : {agg.total_chunks}")
        print(f"    status        : {status}")

    total_chunks = store.count()
    print(f"\nTOTAL CHUNKS IN COLLECTION: {total_chunks}")

if __name__ == "__main__":
    main()