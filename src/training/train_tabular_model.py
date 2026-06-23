from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import load_model_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tabular RF/XGBoost models from input25 NPZ shards.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--paths", default="configs/paths.example.yaml")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-train-shards", type=int, default=None)
    return parser.parse_args()


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def list_shard_sources(root: Path, sources: list[dict[str, Any]], limit: int | None = None) -> list[Path]:
    paths: list[Path] = []
    for source in sources:
        directory = resolve_path(root, source["path"])
        pattern = str(source.get("pattern", "*.npz"))
        found = sorted(directory.glob(pattern))
        if not found:
            raise FileNotFoundError(f"No shards match: {directory / pattern}")
        paths.extend(found)
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError("No shards resolved from configured sources.")
    return paths


def safe_choice(rng: np.random.Generator, indexes: np.ndarray, n: int) -> np.ndarray:
    if indexes.size == 0 or n <= 0:
        return np.empty((0,), dtype=np.int64)
    if indexes.size <= n:
        return indexes
    return rng.choice(indexes, size=n, replace=False)


def sample_pixels_from_shard(
    shard_path: Path,
    ignore_value: int,
    scale: float,
    max_pixels_per_class_per_shard: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with np.load(shard_path, allow_pickle=False) as data:
        x = data["X"].astype("float32", copy=False)
        y = data["Y"].astype(np.int64, copy=False)

    if x.ndim != 4:
        raise ValueError(f"Expected X with shape (patches, height, width, channels), got {x.shape} in {shard_path}")
    if y.ndim != 3:
        raise ValueError(f"Expected Y with shape (patches, height, width), got {y.shape} in {shard_path}")

    x_flat = x.reshape(-1, x.shape[-1])
    y_flat = y.reshape(-1)

    valid = y_flat != ignore_value
    maize_idx = np.flatnonzero(valid & (y_flat == 1))
    non_maize_idx = np.flatnonzero(valid & (y_flat == 0))

    maize_sel = safe_choice(rng, maize_idx, max_pixels_per_class_per_shard)
    non_maize_sel = safe_choice(rng, non_maize_idx, max_pixels_per_class_per_shard)
    selected = np.concatenate([maize_sel, non_maize_sel])

    if selected.size == 0:
        return (
            np.empty((0, x.shape[-1]), dtype="float32"),
            np.empty((0,), dtype=np.uint8),
            {
                "shard": str(shard_path),
                "valid_pixels": int(valid.sum()),
                "sampled_maize": 0,
                "sampled_non_maize": 0,
            },
        )

    rng.shuffle(selected)
    xs = x_flat[selected].astype("float32", copy=False)
    ys = (y_flat[selected] == 1).astype(np.uint8, copy=False)

    stats = {
        "shard": str(shard_path),
        "valid_pixels": int(valid.sum()),
        "available_maize": int(maize_idx.size),
        "available_non_maize": int(non_maize_idx.size),
        "sampled_maize": int((ys == 1).sum()),
        "sampled_non_maize": int((ys == 0).sum()),
    }
    return xs, ys, stats


def cap_global_samples(
    x: np.ndarray,
    y: np.ndarray,
    max_pixels_per_class_total: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    rng = np.random.default_rng(seed)
    maize_idx = np.flatnonzero(y == 1)
    non_maize_idx = np.flatnonzero(y == 0)

    maize_sel = safe_choice(rng, maize_idx, max_pixels_per_class_total)
    non_maize_sel = safe_choice(rng, non_maize_idx, max_pixels_per_class_total)
    selected = np.concatenate([maize_sel, non_maize_sel])
    rng.shuffle(selected)

    summary = {
        "available_maize_total": int(maize_idx.size),
        "available_non_maize_total": int(non_maize_idx.size),
        "selected_maize_total": int(maize_sel.size),
        "selected_non_maize_total": int(non_maize_sel.size),
        "selected_total": int(selected.size),
    }
    return x[selected], y[selected], summary


def build_model(config: dict[str, Any]):
    model_cfg = dict(config.get("model", {}))
    model_type = str(model_cfg.get("type", "")).lower()

    if model_type == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        params = {
            "n_estimators": int(model_cfg.get("n_estimators", 300)),
            "max_depth": model_cfg.get("max_depth", None),
            "min_samples_leaf": int(model_cfg.get("min_samples_leaf", 1)),
            "max_features": model_cfg.get("max_features", "sqrt"),
            "n_jobs": int(model_cfg.get("n_jobs", -1)),
            "random_state": int(model_cfg.get("random_state", config.get("seed", 42))),
            "class_weight": model_cfg.get("class_weight", None),
            "verbose": int(model_cfg.get("verbose", 1)),
        }
        return RandomForestClassifier(**params)

    if model_type == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ModuleNotFoundError as exc:
            raise SystemExit(
                "xgboost is not installed. Install with: pip install xgboost"
            ) from exc

        params = {
            "n_estimators": int(model_cfg.get("n_estimators", 500)),
            "max_depth": int(model_cfg.get("max_depth", 6)),
            "learning_rate": float(model_cfg.get("learning_rate", 0.05)),
            "subsample": float(model_cfg.get("subsample", 0.8)),
            "colsample_bytree": float(model_cfg.get("colsample_bytree", 0.8)),
            "objective": str(model_cfg.get("objective", "binary:logistic")),
            "eval_metric": str(model_cfg.get("eval_metric", "logloss")),
            "tree_method": str(model_cfg.get("tree_method", "hist")),
            "random_state": int(model_cfg.get("random_state", config.get("seed", 42))),
            "n_jobs": int(model_cfg.get("n_jobs", -1)),
        }
        return XGBClassifier(**params)

    raise ValueError("model.type must be one of: random_forest, xgboost")


def main() -> int:
    args = parse_args()
    root = project_root()
    config_path = resolve_path(root, args.config)
    config = load_model_config(config_path, args.paths)

    seed = int(config.get("seed", 42))
    set_seed(seed)

    run_name = args.run_name or f"{config.get('experiment_name', 'tabular_model')}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = root / "outputs" / "runs" / run_name
    if run_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = dict(config.get("data", {}))
    sampling_cfg = dict(config.get("sampling", {}))
    ignore_value = int(data_cfg.get("ignore_value", 255))
    # NPZ shards are already normalized to 0-1; scale_u16 is metadata only here.
    scale = float(data_cfg.get("scale_u16", 10000.0))
    max_per_class_per_shard = int(sampling_cfg.get("max_pixels_per_class_per_shard", 8000))
    max_per_class_total = int(sampling_cfg.get("max_pixels_per_class_total", 800000))

    train_sources = data_cfg["train_sources"]
    train_shards = list_shard_sources(root, train_sources, args.limit_train_shards)

    print(f"Run dir: {run_dir}")
    print(f"Config: {config_path}")
    print(f"Train shards: {len(train_shards)}")
    print(f"Sampling per shard/class: {max_per_class_per_shard}")
    print(f"Global cap per class: {max_per_class_total}")

    rng = np.random.default_rng(seed)
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    shard_stats: list[dict[str, Any]] = []

    started = time.perf_counter()
    for shard_path in tqdm(train_shards, desc="Sampling training pixels", unit="shard"):
        xs, ys, stats = sample_pixels_from_shard(
            shard_path=shard_path,
            ignore_value=ignore_value,
            scale=scale,
            max_pixels_per_class_per_shard=max_per_class_per_shard,
            rng=rng,
        )
        shard_stats.append(stats)
        if xs.size:
            x_parts.append(xs)
            y_parts.append(ys)

    if not x_parts:
        raise RuntimeError("No training pixels sampled.")

    x_train = np.concatenate(x_parts, axis=0)
    y_train = np.concatenate(y_parts, axis=0)
    x_train, y_train, global_summary = cap_global_samples(
        x=x_train,
        y=y_train,
        max_pixels_per_class_total=max_per_class_total,
        seed=seed,
    )

    print("Training matrix:", x_train.shape, x_train.dtype)
    print("Training labels:", y_train.shape, y_train.dtype)
    print("Class counts:", {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))})

    model = build_model(config)
    model.fit(x_train, y_train)

    model_path = run_dir / "model.joblib"
    joblib.dump(model, model_path)

    pd.DataFrame(shard_stats).to_csv(run_dir / "training_sampling_by_shard.csv", index=False)
    summary = {
        "status": "OK",
        "config": relative_path(config_path, root),
        "run_dir": relative_path(run_dir, root),
        "model_path": relative_path(model_path, root),
        "model_type": config["model"]["type"],
        "train_shards": [relative_path(p, root) for p in train_shards],
        "sampling": {
            "max_pixels_per_class_per_shard": max_per_class_per_shard,
            "max_pixels_per_class_total": max_per_class_total,
            **global_summary,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    config_used = {
        "config_path": relative_path(config_path, root),
        "config": config,
        "resolved_train": {
            "train_shards": [relative_path(p, root) for p in train_shards],
            "scale_u16": scale,
            "ignore_value": ignore_value,
        },
    }
    with (run_dir / "config_used.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config_used, f, sort_keys=False, allow_unicode=False)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
