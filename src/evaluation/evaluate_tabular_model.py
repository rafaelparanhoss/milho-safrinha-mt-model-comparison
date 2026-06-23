from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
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

DEFAULT_THRESHOLDS = [round(float(value), 2) for value in np.arange(0.10, 0.9001, 0.05)]


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    def update(self, probabilities: np.ndarray, target: np.ndarray, valid_mask: np.ndarray, threshold: float) -> None:
        pred = probabilities >= threshold
        truth = target == 1
        valid = valid_mask.astype(bool)

        self.tp += int((pred & truth & valid).sum())
        self.fp += int((pred & ~truth & valid).sum())
        self.tn += int((~pred & ~truth & valid).sum())
        self.fn += int((~pred & truth & valid).sum())

    def metrics(self) -> dict[str, float | int]:
        valid = self.tp + self.fp + self.tn + self.fn
        precision = safe_div(self.tp, self.tp + self.fp)
        recall = safe_div(self.tp, self.tp + self.fn)
        f1 = safe_div(2.0 * precision * recall, precision + recall)
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": safe_div(self.tp, self.tp + self.fp + self.fn),
            "accuracy": safe_div(self.tp + self.tn, valid),
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "valid_pixels": valid,
            "true_positive_pixels": self.tp + self.fn,
            "predicted_positive_pixels": self.tp + self.fp,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate tabular RF/XGBoost models on input25 NPZ shards.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--paths", default="configs/paths.example.yaml")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--model-file", default="model.joblib")
    parser.add_argument("--limit-shards", type=int, default=None)
    parser.add_argument("--batch-pixels", type=int, default=500000)
    parser.add_argument("--output-dir-name", default="evaluation")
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


def safe_div(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else float(numerator / denominator)


def threshold_label(threshold: float) -> str:
    return f"{threshold:.2f}".replace(".", "p")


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


def predict_proba_positive(model: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1].astype("float32", copy=False)
        return proba.reshape(-1).astype("float32", copy=False)
    pred = model.predict(x)
    return pred.astype("float32", copy=False)


def evaluate_split(
    model: Any,
    shard_paths: list[Path],
    split: str,
    ignore_value: int,
    scale: float,
    thresholds: list[float],
    batch_pixels: int,
) -> list[dict[str, Any]]:
    confusion_by_threshold = {threshold: Confusion() for threshold in thresholds}

    for shard_path in tqdm(shard_paths, desc=f"Evaluating {split}", unit="shard"):
        with np.load(shard_path, allow_pickle=False) as data:
            x = data["X"].astype("float32", copy=False)
            y = data["Y"].astype(np.int64, copy=False)

        x_flat = x.reshape(-1, x.shape[-1])
        y_flat = y.reshape(-1)
        valid_mask = y_flat != ignore_value
        target = (y_flat == 1).astype(np.uint8, copy=False)

        for start in range(0, x_flat.shape[0], batch_pixels):
            stop = min(start + batch_pixels, x_flat.shape[0])
            valid_chunk = valid_mask[start:stop]
            if not valid_chunk.any():
                continue
            probs = predict_proba_positive(model, x_flat[start:stop])
            target_chunk = target[start:stop]
            for threshold, confusion in confusion_by_threshold.items():
                confusion.update(probs, target_chunk, valid_chunk, threshold)

    return [
        {"split": split, "threshold": threshold, **confusion_by_threshold[threshold].metrics()}
        for threshold in thresholds
    ]


def main() -> int:
    args = parse_args()
    root = project_root()
    config_path = resolve_path(root, args.config)
    run_dir = resolve_path(root, args.run_dir)
    model_path = run_dir / args.model_file

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    config = load_model_config(config_path, args.paths)
    data_cfg = dict(config.get("data", {}))
    ignore_value = int(data_cfg.get("ignore_value", 255))
    # NPZ shards are already normalized to 0-1; scale_u16 is metadata only here.
    scale = float(data_cfg.get("scale_u16", 10000.0))

    source_groups = {
        "primary_val": data_cfg["primary_val_sources"],
        "primary_test": data_cfg["primary_test_sources"],
        "secondary_val": data_cfg["secondary_val_sources"],
        "secondary_test": data_cfg["secondary_test_sources"],
    }
    shards_by_split = {
        split: list_shard_sources(root, sources, args.limit_shards)
        for split, sources in source_groups.items()
    }

    model = joblib.load(model_path)
    output_dir = run_dir / args.output_dir_name
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for split, paths in shards_by_split.items():
        rows.extend(
            evaluate_split(
                model=model,
                shard_paths=paths,
                split=split,
                ignore_value=ignore_value,
                scale=scale,
                thresholds=DEFAULT_THRESHOLDS,
                batch_pixels=args.batch_pixels,
            )
        )

    sweep = pd.DataFrame(rows)
    val_sweep = sweep.loc[sweep["split"].eq("primary_val")]
    best_threshold = float(val_sweep.loc[val_sweep["f1"].idxmax(), "threshold"])
    metrics_0p50 = sweep.loc[sweep["threshold"].round(2).eq(0.50)].copy()
    best_metrics = sweep.loc[sweep["threshold"].round(2).eq(round(best_threshold, 2))].copy()

    sweep.to_csv(output_dir / "threshold_sweep.csv", index=False)
    metrics_0p50.to_csv(output_dir / "metrics_by_split_threshold_0p50.csv", index=False)
    best_metrics.to_csv(output_dir / "best_threshold_metrics.csv", index=False)

    summary = {
        "status": "OK",
        "run_dir": relative_path(run_dir, root),
        "model_path": relative_path(model_path, root),
        "config": relative_path(config_path, root),
        "shards_by_split": {split: len(paths) for split, paths in shards_by_split.items()},
        "threshold_0p50": metrics_0p50.to_dict(orient="records"),
        "best_threshold": best_threshold,
        "best_threshold_metrics": best_metrics.to_dict(orient="records"),
        "outputs": {
            "threshold_sweep": relative_path(output_dir / "threshold_sweep.csv", root),
            "metrics_0p50": relative_path(output_dir / "metrics_by_split_threshold_0p50.csv", root),
            "best_threshold_metrics": relative_path(output_dir / "best_threshold_metrics.csv", root),
        },
    }
    (output_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Evaluation summary")
    print(f"- Best threshold by primary_val F1: {best_threshold:.2f}")
    for _, row in metrics_0p50.iterrows():
        print(
            f"- {row['split']} @0.50: "
            f"f1={row['f1']:.4f} iou={row['iou']:.4f} "
            f"precision={row['precision']:.4f} recall={row['recall']:.4f}"
        )
    print(f"- Outputs: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
