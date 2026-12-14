"""Application settings read from environment variables."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DATA_DIR_ENV = "DATA_DIR"
DEFAULT_DATA_DIR = Path("data/store")  # excluded from Git by .gitignore (data/*)


@dataclass(frozen=True)
class StorageSettings:
    data_dir: Path = DEFAULT_DATA_DIR

    @property
    def catalog_path(self) -> Path:
        return self.data_dir / "catalog.sqlite3"

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / "chroma"

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "StorageSettings":
        environ = os.environ if environ is None else environ
        raw = environ.get(DATA_DIR_ENV, "").strip()
        return cls(data_dir=Path(raw) if raw else DEFAULT_DATA_DIR)
