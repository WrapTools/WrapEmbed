# config/defaults.py

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    target_tokens: int = 350
    max_tokens: int = 450
    overlap_tokens: int = 60
    min_tokens: int = 120

# ----------------------------------------
# Embedding file type policy
# ----------------------------------------
# Embedding extensions
#
# Only human-readable narrative text formats should be embedded.
# Structured config formats (json/yaml/toml) often degrade vector
# search quality and are excluded by default.
#
# JSON is logged when encountered so we don't silently miss data.


# Extensions allowed to be embedded
ALLOWED_EMBED_EXTS = {
    ".txt",
    ".md",
    ".rst",
}

# JSON intentionally excluded for now
JSON_EXT = ".json"
