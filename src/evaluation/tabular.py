from __future__ import annotations

from src.utils.files import ROOT, resolve_path, relative_path, load_yaml
from src.data.shards import list_shard_sources
from src.evaluation.classification_metrics import Confusion as Counts, threshold_label
from src.models.tabular import predict_proba_positive

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

DEFAULT_THRESHOLDS = [0.50]


class Confusion(Counts):
    def update(self, probabilities: np.ndarray, target: np.ndarray, valid_mask: np.ndarray, threshold: float) -> None:
        pred = probabilities >= threshold
        truth = target == 1
        valid = valid_mask.astype(bool)

        self.tp += int((pred & truth & valid).sum())
        self.fp += int((pred & ~truth & valid).sum())
        self.tn += int((~pred & ~truth & valid).sum())
        self.fn += int((~pred & truth & valid).sum())

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate tabular RF/XGBoost models on input25 NPZ shards.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--model-file", default="model.joblib")
    parser.add_argument("--limit-shards", type=int, default=None)
    parser.add_argument("--batch-pixels", type=int, default=500000)
    parser.add_argument("--output-dir-name", default="evaluation")
    return parser.parse_args()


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
    root = ROOT
    config_path = resolve_path(root, args.config)
    run_dir = resolve_path(root, args.run_dir)
    model_path = run_dir / args.model_file

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    config = load_yaml(config_path)
    data_cfg = dict(config.get("data", {}))
    ignore_value = int(data_cfg.get("ignore_value", 255))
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
        if sources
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
    best_threshold = 0.50  # Fixed benchmark; keep the original output schema.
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
    print(f"- Common threshold: {best_threshold:.2f}")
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
