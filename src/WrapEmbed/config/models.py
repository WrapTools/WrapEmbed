# config/models.py

from dataclasses import dataclass, field
from typing import Dict, Optional
from enum import Enum


class HNSWSpace(str, Enum):
    COSINE = "cosine"
    L2 = "l2"
    IP = "ip"


class EncodingFormat(str, Enum):
    FLOAT = "float"
    INT = "int"
    BINARY = "binary"


@dataclass
class EmbeddingConfig:
    name: str
    embed_ext: str
    provider: str
    max_tokens: int
    model: Optional[str] = None
    chunk_size: Optional[int] = None
    encoding_format: EncodingFormat = EncodingFormat.FLOAT
    description: str = ""
    hnsw_space: HNSWSpace = HNSWSpace.COSINE
    embedding_dim: Optional[int] = None
    required_libraries: Optional[list[str]] = None

    def __post_init__(self):
        if self.chunk_size is None:
            self.chunk_size = self.max_tokens - 100 if self.max_tokens > 100 else self.max_tokens


@dataclass
class ConfigManager:
    configs: Dict[str, EmbeddingConfig] = field(default_factory=dict)
    active_name: Optional[str] = None  # Track the currently active configuration

    def __post_init__(self):
        # Load default configurations
        self.configs = {
            "small3": EmbeddingConfig(
                name="small3",
                embed_ext=".sml3",
                provider="OpenAI",
                model="text-embedding-3-small",
                max_tokens=8191,
                encoding_format=EncodingFormat.FLOAT,
                hnsw_space=HNSWSpace.COSINE,
                embedding_dim=1536,
                description="Small model embedding with reduced token limit",
                required_libraries=["openai"],
            ),
            "large3": EmbeddingConfig(
                name="large3",
                embed_ext=".lrg3",
                provider="OpenAI",
                model="text-embedding-3-large",
                max_tokens=8191,
                encoding_format=EncodingFormat.FLOAT,
                hnsw_space=HNSWSpace.COSINE,
                embedding_dim=3072,
                description="Large model embedding with reduced token limit",
                required_libraries=["openai"],
            ),
            "ada002": EmbeddingConfig(
                name="ada002",
                embed_ext=".ada2",
                provider="OpenAI",
                model="text-embedding-ada-002",
                max_tokens=8191,
                encoding_format=EncodingFormat.FLOAT,
                hnsw_space=HNSWSpace.COSINE,
                embedding_dim=1536,
                description="ADA 002 model embedding with reduced token limit",
                required_libraries=["openai"],
            ),
            "chroma_default": EmbeddingConfig(
                name="chroma_default",
                embed_ext=".cra1",
                provider="Chroma",
                model=None,  # None indicates using Chroma's default model
                max_tokens=8191,
                encoding_format=EncodingFormat.FLOAT,
                hnsw_space=HNSWSpace.COSINE,
                embedding_dim=384,
                description="Chroma default model (all-MiniLM-L6-v2) for embeddings",
                required_libraries=["chromadb"],
            ),
            "chroma_mpnet2": EmbeddingConfig(
                name="chroma_mpnet2",
                embed_ext=".mpnt2",
                provider="Chroma",
                model="all-mpnet-base-v2",
                max_tokens=8191,
                encoding_format=EncodingFormat.FLOAT,
                hnsw_space=HNSWSpace.COSINE,
                embedding_dim=768,
                description="Chroma model (all-mpnet-base-v2) for embeddings",
                required_libraries=["chromadb", "sentence_transformers"],
            )
        }
        # Set the first configuration as active by default
        self.active_name = "small3"

    def set_active(self, name: str) -> None:
        """Set the active configuration by name."""
        if name not in self.configs:
            raise ValueError(f"No configuration named '{name}'")
        self.active_name = name

    @property
    def active_config(self) -> EmbeddingConfig:
        """Retrieve the currently active configuration."""
        if self.active_name is None:
            raise ValueError("No active configuration set.")
        return self.configs[self.active_name]

    def get_active_config_details(self) -> dict:
        """Get all details of the active configuration as a dictionary."""
        return self.active_config.__dict__

    # Properties to access fields from the active configuration
    @property
    def embed_ext(self) -> str:
        return self.active_config.embed_ext

    @property
    def provider(self) -> str:
        return self.active_config.provider

    @property
    def model(self) -> str:
        return self.active_config.model

    @property
    def max_tokens(self) -> int:
        return self.active_config.max_tokens

    @property
    def chunk_size(self) -> int:
        return self.active_config.chunk_size

    @property
    def encoding_format(self) -> EncodingFormat:
        return self.active_config.encoding_format

    @property
    def description(self) -> str:
        return self.active_config.description

    @property
    def hnsw_space(self) -> HNSWSpace:
        return self.active_config.hnsw_space

    @property
    def embedding_dim(self) -> Optional[int]:
        return self.active_config.embedding_dim

    def list_configs(self) -> list:
        """List all configuration names."""
        return list(self.configs.keys())
