"""Typed settings, loaded from ``config/settings.yaml``.

Pydantic gives one validated object the whole project shares: seeds, the local
embedding model, detector thresholds, scan scope, and output paths. Environment
variables prefixed ``SEMDUP_`` override individual fields for quick experiments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "settings.yaml"


class EmbeddingSettings(BaseModel):
    """The local embedding model. Local and keyless is the privacy guarantee."""

    model: str = "all-MiniLM-L6-v2"
    dimensions: int = 384
    local_only: bool = True


class Thresholds(BaseModel):
    """Similarity at or above which a detector calls a pair a duplicate."""

    exact: float = 1.0
    token: float = 0.60
    embedding: float = 0.80


class ScanSettings(BaseModel):
    """Scope for a Slopo run. Slopo does not follow .gitignore."""

    source_dir: str = "src"
    exclude: list[str] = Field(default_factory=lambda: ["tests/", "notebooks/"])


class Settings(BaseSettings):
    """The whole validated configuration."""

    model_config = SettingsConfigDict(env_prefix="SEMDUP_", env_nested_delimiter="__")

    seed: int = 7
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    thresholds: Thresholds = Field(default_factory=Thresholds)
    scan: ScanSettings = Field(default_factory=ScanSettings)

    data_dir: Path = Path("data")
    figures_dir: Path = Path("outputs/figures")
    figure_data_dir: Path = Path("outputs/data")

    def as_absolute(self, value: Path) -> Path:
        """Resolve a configured path against the repo root when it is relative."""
        return value if value.is_absolute() else REPO_ROOT / value


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def load_settings(path: Path | str = DEFAULT_CONFIG_PATH) -> Settings:
    """Build Settings from a YAML file, with env overrides applied by pydantic."""
    data = _read_yaml(Path(path))
    paths: dict[str, Any] = data.pop("paths", {}) if isinstance(data.get("paths"), dict) else {}
    flat: dict[str, Any] = dict(data)
    flat.update(paths)
    return Settings(**flat)
