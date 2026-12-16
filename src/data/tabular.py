from pathlib import Path
from typing import Any
import numpy as np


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
