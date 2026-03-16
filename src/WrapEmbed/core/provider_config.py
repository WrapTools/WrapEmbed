from dataclasses import dataclass
from typing import Optional


@dataclass(slots=True)
class ProviderConfig:
    name: str
    api_key: str
    default_model: str
    current_model: Optional[str] = None
    base_url: Optional[str] = None

    def get_model(self) -> str:
        return self.current_model or self.default_model
