# examples/e2e_all_in_one.py

from pathlib import Path

from WrapEmbed import ChromaStore, Embedder
from WrapEmbed.config.defaults import ChunkingConfig
from WrapEmbed.core.types import SourceText
from WrapEmbed.chunking.chunking import chunk_text
from WrapEmbed.utils.config_helpers import provider_config_from_secrets
from WrapEmbed.providers import PROVIDER_VENICE, PROVIDER_OPENAI


def main() -> None:
    # --- project knobs (your app owns these) ---
    provider_name = PROVIDER_VENICE  # "openai" also works
    persist_dir = Path("./_demo_db")
    collection = "collection_name"   # must be >= 3 chars
    project_name = "DEMO"
    # ------------------------------------------

    # --- Chunking defaults demo (no config) ---
    demo_text = ("Sentence one. Sentence two. Sentence three.\n" * 400)
    demo_chunks = chunk_text(doc_id="chunk_demo", text=demo_text)
    print("CHUNKING DEFAULTS:", "chunks=", len(demo_chunks), "first_len=",
        len(demo_chunks[0].text) if demo_chunks else 0)

    store = ChromaStore(persist_dir=persist_dir, collection_name=collection)

    if provider_name == PROVIDER_VENICE:
        cfg = provider_config_from_secrets(
            provider_name=PROVIDER_VENICE,
            api_key_env="VENICE_API_KEY",
            default_model="text-embedding-bge-m3",
            base_url="https://api.venice.ai/api/v1",
        )
    else:
        cfg = provider_config_from_secrets(
            provider_name=PROVIDER_OPENAI,
            api_key_env="OPENAI_API_KEY",
            default_model="text-embedding-3-small",
            base_url="https://api.openai.com",
        )

    # Chunking tuned for narrative retrieval (override defaults if you want)
    chunking = ChunkingConfig(target_tokens=350, max_tokens=450, overlap_tokens=60, min_tokens=120)

    e = Embedder.with_provider(
        provider_config=cfg,
        store=store,
        provider_name=provider_name,
        chunking=chunking,
    )

    # --- Guardrails demo ---
    # 1) metadata['source_id'] must not conflict with source_id arg (should raise)
    try:
        e.add_text(source_id="A", text="hello " * 300, metadata={"source_id": "B"})
    except ValueError as ex:
        print("OK metadata guard:", ex)

    # 2) add_text() is insert-only (should raise if the source already exists)
    e.replace_text(source_id="X", text="hello " * 300, metadata={"project": project_name})
    try:
        e.add_text(source_id="X", text="hello again " * 300, metadata={"project": project_name})
    except ValueError as ex:
        print("OK add-twice fails:", ex)

    # 3) replace_text() overwrites same source_id; prove old content is gone-ish by querying after v2
    replace_demo_id = "bio:harvey:notes_replace_demo"
    e.replace_text(
        source_id = replace_demo_id,
        text = ("He fixed broken equipment constantly.\n" * 40),
        metadata = {"project": project_name, "source_type": "bio_notes"},
    )
    e.replace_text(
        source_id = replace_demo_id,
        text = ("He repaired wagons and tools with spare parts.\n" * 40),
        metadata = {"project": project_name, "source_type": "bio_notes"},
    )
    hits_after = e.query(text="wagons and tools", k=3, where={"source_id": replace_demo_id})
    print("\nREPLACE-TWICE HITS (after v2):")
    for h in hits_after:
        print("-", h.id, f"dist={h.distance:.4f}", h.text[:120].replace("\n", " ") + "...")

    # --- Versioned sources example (keeps history) ---
    base = "bio:harvey:chapter1_notes"
    v1 = Embedder.versioned_source_id(base, 1)
    v2 = Embedder.versioned_source_id(base, 2)

    # Insert-only: add_text() will fail if source exists
    # So for demos we use replace_text() to be rerunnable.
    res_v1 = e.replace_text(
        source_id=v1,
        text=("Harvey worked long days on the ranch. He fixed broken equipment with whatever was on hand.\n" * 40),
        metadata={"project": project_name, "source_type": "bio_notes"},
    )
    print("REPLACE v1:", res_v1)

    res_v2 = e.replace_text(
        source_id=v2,
        text=("Neighbors came by during harvest season. Harvey repaired wagons and tools with spare parts.\n" * 40),
        metadata={"project": project_name, "source_type": "bio_notes"},
    )
    print("REPLACE v2:", res_v2)

    # --- Batch add_texts() demo (insert-only) ---
    # Make it rerunnable by deleting these sources first.
    add_batch_ids = ["foia:add_invoice_001@v001", "foia:add_memo_001@v001"]
    for sid in add_batch_ids:
        store.delete_where({"source_id": sid})

    add_items = [
        SourceText(
            source_id = "foia:add_invoice_001@v001",
            text = ("Invoice number 77777 paid.\n" * 30),
            metadata = {"project": project_name, "source_type": "invoice"},
        ),
        SourceText(
            source_id = "foia:add_memo_001@v001",
            text = ("Memo about schedule and permitting delays.\n" * 30),
            metadata = {"project": project_name, "source_type": "memo"},
        ),
    ]
    add_res = e.add_texts(add_items)
    print("BATCH ADD:", add_res)

    # --- Batch add example (FOIA-style corpus) ---
    foia_items = [
        SourceText(
            source_id="foia:invoice_001@v001",
            text=("Invoice number 12345 paid. Line items include materials and overtime.\n" * 25),
            metadata={"project": project_name, "source_type": "invoice"},
        ),
        SourceText(
            source_id="foia:memo_001@v001",
            text=("Memo: project delays due to permitting and contractor scheduling.\n" * 25),
            metadata={"project": project_name, "source_type": "memo"},
        ),
    ]
    foia_res = e.replace_texts(foia_items)
    print("BATCH REPLACE:", foia_res)

    # --- Inspection ---
    print("\nSTORE TOTAL CHUNKS:", store.count())
    print("Chunks for v2:", e.count_chunks_for_source(source_id=v2))
    print("IDs for replace_demo_id:", store.get_ids_where({"source_id": replace_demo_id})[:5], "...")

    # --- Query chunks (within a specific source) ---
    hits = e.query(
        text="repair wagons and tools",
        k=5,
        where={"source_id": v2},
    )
    print("\nTOP CHUNKS (within v2):")
    for h in hits:
        snippet = h.text.replace("\n", " ")[:160]
        print(f"- {h.id}  dist={h.distance:.4f}  chunk_index={h.metadata.get('chunk_index')}")
        print(f"  {snippet}...")

    # --- Query across the whole DB, but dedupe by source ---
    src_hits = e.query_sources(text="invoice number", k_sources=3)
    print("\nTOP SOURCES (deduped):")
    for h in src_hits:
        sid = h.metadata.get("source_id")
        stype = h.metadata.get("source_type")
        print(f"- {sid}  type={stype}  best_chunk={h.id}  dist={h.distance:.4f}")

    grouped = e.query_grouped(text="invoice number", k_sources=2, per_source_k=2)
    print("\nTOP SOURCES (with top chunks):")
    for sid, hs in grouped.items():
        print(f"- {sid}")
        for h in hs:
            snippet = h.text.replace("\n", " ")[:120]
            print(f"  * {h.id} dist={h.distance:.4f}  {snippet}...")

    print("\nDONE")


if __name__ == "__main__":
    main()

