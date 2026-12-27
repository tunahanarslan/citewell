"""All settings in one place. Each one can be changed with an environment variable."""

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


@dataclass(frozen=True)
class Settings:
    database_url: str = field(
        default_factory=lambda: _env(
            "CITEWELL_DATABASE_URL", "postgresql://citewell:citewell@127.0.0.1:54395/citewell"
        )
    )
    documents_dir: Path = field(default_factory=lambda: Path(_env("CITEWELL_DOCUMENTS", "data/documents")))
    model_dir: Path = field(default_factory=lambda: Path(_env("CITEWELL_MODEL_DIR", ".cache/models")))
