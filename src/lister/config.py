"""Load settings from config.local.yaml (git-ignored), falling back to config.example.yaml."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_CONFIG = PROJECT_ROOT / "config.local.yaml"
EXAMPLE_CONFIG = PROJECT_ROOT / "config.example.yaml"

DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
DB_PATH = DATA_DIR / "app.db"


def config_path() -> Path:
    """Which config file is in use: $LISTER_CONFIG, then config.local.yaml, then the example."""
    env = os.environ.get("LISTER_CONFIG")
    if env:
        return Path(env).expanduser()
    if LOCAL_CONFIG.exists():
        return LOCAL_CONFIG
    return EXAMPLE_CONFIG


def _expand(value: str) -> Path:
    """Expand ~ and $VARS; relative paths are taken from the project root."""
    p = Path(os.path.expandvars(value)).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: Path | None = None) -> dict[str, Any]:
    path = path or config_path()
    with path.open(encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}
    paths = cfg.setdefault("paths", {})
    for key, value in list(paths.items()):
        if isinstance(value, str):
            paths[key] = _expand(value)
    cfg["_source"] = path
    return cfg
