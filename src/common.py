from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root() / path


def load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(resolve_path(path).read_text(encoding="utf-8")) or {}


def load_model_config(config_path: str | Path, paths_path: str | Path | None = None) -> dict[str, Any]:
    config = load_yaml(config_path)
    if not paths_path:
        return config

    paths = load_yaml(paths_path)
    data = config.setdefault("data", {})
    data["input_dir"] = paths["input_tiles_dir"]
    source_keys = {
        "train_sources": "train_shards_dir",
        "primary_val_sources": "primary_val_shards_dir",
        "primary_test_sources": "primary_test_shards_dir",
        "secondary_val_sources": "secondary_val_shards_dir",
        "secondary_test_sources": "secondary_test_shards_dir",
    }
    for field, key in source_keys.items():
        if key in paths:
            data[field] = [{"path": paths[key], "pattern": "*.npz"}]
    config["paths"] = paths
    return config
