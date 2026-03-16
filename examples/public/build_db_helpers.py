# examples/build_db_2.py

from pathlib import Path
from WrapEmbed import ingest_texts
from WrapEmbed.providers import PROVIDER_VENICE, PROVIDER_OPENAI

from WrapEmit import configure_cli
configure_cli()


# ============================================================================
# REQUIRED (minimal)
# ----------------------------------------------------------------------------
# These are the only values you normally need to set.
# Everything else below has safe defaults.
# ============================================================================

DATA_DIR = Path("../data")         # Directory containing source files
PROJECT = "Project_Name"          # Logical project name (used for DB layout)
PROVIDER = PROVIDER_VENICE

# DATA_DIR = Path("/home/dave/Data/Current/Projects/OSINT/TransparentSD/Information requests/Balboa Park Parking/Response_25_6794_txt/")         # Directory containing source files
# PROJECT = "TSD_25_6794"          # Logical project name (used for DB layout)
# PROVIDER = "venice"

# ============================================================================
# OPTIONAL (defaults shown for clarity)
# ----------------------------------------------------------------------------
# You usually do NOT need to change these unless you want custom behavior.
# ============================================================================

# COLLECTION = "FOIA"
# Defaults to PROJECT if omitted.
# Must be stable once created (Chroma collection name).

# SOURCE_PREFIX = "fia:ancestor"
# Optional logical namespace for source IDs.
# If omitted, defaults to PROJECT.
#
# Final source_id format:
#   {SOURCE_PREFIX}:{filename_stem}@vNNN

VERSION = 1
# Optional versioning for reruns or revisions.
# Version 1 -> "@v001".
# Increment only when you want parallel versions in the DB.

# ============================================================================
# INPUT FILES
# ----------------------------------------------------------------------------
# Either FILES or GLOB can be used.
# If both are provided, FILES wins.
# ============================================================================

FILES = [
    "File1.txt",
    "File2.txt",
]

# FILES = [
#     "10-24-2025.txt",
#     "11-21-2025.txt",
#     "Portal responses.txt",
# ]

# ============================================================================
# OPTIONAL: CHUNKING OVERRIDES
# ----------------------------------------------------------------------------
# Safe defaults are used if omitted.
# Only override if you know why you need to.
# ============================================================================

CHUNKING = {
    "target_tokens": 900,
    "max_tokens": 1100,
    "overlap_tokens": 150,
    "min_tokens": 300,
}

# CHUNKING = {
#     "target_tokens": 550,
#     "max_tokens": 750,
#     "overlap_tokens": 140,
#     "min_tokens": 220,
# }

# ------------------------------

result = ingest_texts(
    data_dir=DATA_DIR,
    project=PROJECT,
    # collection=COLLECTION,
    # source_prefix=SOURCE_PREFIX,
    version=VERSION,
    provider=PROVIDER,
    files=FILES,           # OR omit and use glob=...
    chunking=CHUNKING,     # OR omit to use library defaults
)

print(result.summary())

if result.missing:
    print("\nMissing:")
    for m in result.missing:
        print(" -", m)

if result.failed:
    print("\nFailed:")
    for path, err in result.failed:
        print(" -", path, "->", err)