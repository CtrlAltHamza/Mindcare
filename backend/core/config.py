"""Runtime configuration for the additive care services."""

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class RuntimeConfig:
    database_path: str
    knowledge_base_path: Path

    @classmethod
    def from_environment(cls) -> "RuntimeConfig":
        root = Path(__file__).resolve().parents[2]
        return cls(
            database_path=os.environ.get(
                "MINDCARE_CARE_DB", str(root / "mindcare_care.sqlite3")
            ),
            knowledge_base_path=root / "knowledge_base" / "corpus.json",
        )
