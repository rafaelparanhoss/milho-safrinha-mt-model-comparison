from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt


try:
    import torch
    from torch import nn
except ModuleNotFoundError as exc:
    raise SystemExit("PyTorch is not installed. Install the dependencies in requirements.txt.") from exc

from src.models.catalog import REPORT_ORDER
from src.models.factory import build_model, predict_proba_positive, select_device
from src.utils.files import ROOT, list_shard_sources, load_yaml, relative_path


THRESHOLD = 0.50


def safe_div(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else float(numerator / denominator)


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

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


class TabularCounts(Confusion):
    def update(self, probabilities: np.ndarray, target: np.ndarray, valid_mask: np.ndarray, threshold: float) -> None:
        pred = probabilities >= threshold
        truth = target == 1
        valid = valid_mask.astype(bool)

        self.tp += int((pred & truth & valid).sum())
        self.fp += int((pred & ~truth & valid).sum())
        self.tn += int((~pred & ~truth & valid).sum())
        self.fn += int((~pred & truth & valid).sum())


class SegmentationCounts(Confusion):
    def update(self, probabilities: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor, threshold: float) -> None:
        valid = valid_mask.bool()
        pred = probabilities >= threshold
        truth = target >= 0.5
        self.tp += int((pred & truth & valid).sum().item())
        self.fp += int((pred & ~truth & valid).sum().item())
        self.tn += int((~pred & ~truth & valid).sum().item())
        self.fn += int((~pred & truth & valid).sum().item())


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def train_settings(config: dict[str, Any], run_config: dict[str, Any]) -> dict[str, Any]:
    train_config = dict(config.get("train", {}))
    resolved = run_config.get("resolved_train", {})
    if isinstance(resolved, dict):
        train_config.update(resolved)
    return train_config


def load_model(checkpoint_path: Path, model_config: dict[str, Any], device: torch.device) -> nn.Module:
    model = build_model(model_config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.eval()
    return model


def evaluate_tabular(
    model: Any,
    shard_paths: list[Path],
    split: str,
    ignore_value: int,
    batch_pixels: int,
) -> dict:
    counts = TabularCounts()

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
            counts.update(probs, target_chunk, valid_chunk, THRESHOLD)

    return counts.metrics()


def evaluate_segmentation(model: nn.Module, shard_paths: list[Path], split: str, device: torch.device, batch_size: int, ignore_value: int) -> dict:
    counts = SegmentationCounts()
    with torch.no_grad():
        for shard_path in tqdm(shard_paths, desc=f"Evaluating {split}", unit="shard"):
            with np.load(shard_path, allow_pickle=False) as data:
                x_np = data["X"]
                y_np = data["Y"]
            for start in range(0, x_np.shape[0], batch_size):
                stop = min(start + batch_size, x_np.shape[0])
                x = torch.from_numpy(x_np[start:stop]).permute(0, 3, 1, 2).contiguous().float().to(device)
                y = torch.from_numpy(y_np[start:stop].astype(np.int64, copy=False)).to(device)
                target = (y == 1).float().unsqueeze(1)
                valid_mask = (y != ignore_value).unsqueeze(1)
                probabilities = torch.sigmoid(model(x))
                counts.update(probabilities, target, valid_mask, THRESHOLD)
    return counts.metrics()


def stretch_rgb(x: np.ndarray) -> np.ndarray:
    channels = x.shape[-1]
    if channels >= 5:
        indexes = [3, 4, 2]
    elif channels >= 3:
        indexes = [0, 1, 2]
    else:
        indexes = [0, 0, 0]
    rgb = x[..., indexes].astype("float32", copy=False)
    lo = np.nanpercentile(rgb, 2, axis=(0, 1))
    hi = np.nanpercentile(rgb, 98, axis=(0, 1))
    denom = np.where(hi > lo, hi - lo, 1.0)
    return np.clip((rgb - lo) / denom, 0.0, 1.0)


def patch_type(y: np.ndarray, min_pos: int, min_neg: int) -> str:
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos >= min_pos:
        return "positive"
    if n_pos < min_pos and n_neg >= min_neg:
        return "negative"
    return "mixed"


def safe_filename(text: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in text)


def save_patch_figure(path: Path, x: np.ndarray, y: np.ndarray, prob: np.ndarray, title: str, threshold: float) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(16, 4))
    axes[0].imshow(stretch_rgb(x))
    axes[0].set_title("Input RGB")
    axes[1].imshow(y, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("GT")
    im = axes[2].imshow(prob, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[2].set_title("Prob")
    axes[3].imshow(prob >= 0.5, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title("Pred 0.50")
    axes[4].imshow(prob >= threshold, cmap="gray", vmin=0, vmax=1)
    axes[4].set_title(f"Pred {threshold:.2f}")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    fig.suptitle(title)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_visual_examples(model: nn.Module, shards_by_split: dict[str, list[Path]], examples_dir: Path, device: torch.device, threshold: float, min_pos: int, min_neg: int, n_per_type: int, seed: int) -> list[dict[str, Any]]:
    examples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for split in [name for name in shards_by_split if "val" in name or "test" in name]:
            counts = {"positive": 0, "negative": 0}
            paths = list(shards_by_split[split])
            rng.shuffle(paths)
            for shard_path in paths:
                if all(value >= n_per_type for value in counts.values()):
                    break
                with np.load(shard_path, allow_pickle=False) as data:
                    x_np = data["X"]
                    y_np = data["Y"]
                    tile_ids = data["tile_id"] if "tile_id" in data.files else np.array([shard_path.stem] * x_np.shape[0])
                    rows = data["row"] if "row" in data.files else np.full(x_np.shape[0], -1)
                    cols = data["col"] if "col" in data.files else np.arange(x_np.shape[0])
                order = np.arange(x_np.shape[0])
                rng.shuffle(order)
                for patch_index in order:
                    y = y_np[int(patch_index)]
                    kind = patch_type(y, min_pos, min_neg)
                    if kind not in counts or counts[kind] >= n_per_type:
                        continue
                    x = x_np[int(patch_index)]
                    x_tensor = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).contiguous().float().to(device)
                    prob = torch.sigmoid(model(x_tensor)).squeeze().detach().cpu().numpy()
                    tile_id = str(tile_ids[int(patch_index)])
                    row = int(rows[int(patch_index)])
                    col = int(cols[int(patch_index)])
                    output_path = examples_dir / safe_filename(f"{split}_{kind}_{counts[kind] + 1}_{tile_id}_r{row}_c{col}.png")
                    save_patch_figure(output_path, x, y, prob, f"{split} | {kind} | {tile_id} | row={row} col={col}", threshold)
                    counts[kind] += 1
                    records.append({"split": split, "patch_type": kind, "shard_file": str(shard_path), "patch_index_in_shard": int(patch_index), "tile_id": tile_id, "row": row, "col": col, "png": str(output_path)})
                    if all(value >= n_per_type for value in counts.values()):
                        break
    return records


def write_training_figures(train_log_path: Path, figures_dir: Path) -> None:
    if not train_log_path.exists():
        return
    log = pd.read_csv(train_log_path)
    for metric, ylabel, filename in [("loss", "Loss", "train_val_loss.png"), ("f1", "F1", "train_val_f1.png")]:
        train_col = f"train_{metric}"
        val_col = f"val_{metric}"
        if {"epoch", train_col, val_col}.issubset(log.columns):
            plt.figure(figsize=(8, 5))
            plt.plot(log["epoch"], log[train_col], label="train")
            plt.plot(log["epoch"], log[val_col], label="val")
            plt.xlabel("Epoch")
            plt.ylabel(ylabel)
            plt.grid(alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(figures_dir / filename, dpi=150)
            plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate labelled pixels in the validation and test shards.")
    parser.add_argument("--model", required=True, choices=REPORT_ORDER)
    parser.add_argument("--limit-shards", type=int)
    parser.add_argument("--batch-pixels", type=int, default=500000)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device")
    parser.add_argument("--num-examples-per-type", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    benchmark = load_yaml(ROOT / "configs/inference.yaml")
    if benchmark["threshold"] != THRESHOLD:
        raise ValueError("The benchmark requires threshold 0.50")
    spec = benchmark["models"][args.model]
    run_dir = ROOT / spec["run_dir"]
    artifact = run_dir / spec["artifact"]
    config = load_yaml(ROOT / spec["config"])
    data = config["data"]
    ignore = int(data.get("ignore_value", 255))
    tabular = spec["family"] == "tabular"
    shards = {}
    for split in ("primary_val", "primary_test", "secondary_val", "secondary_test"):
        sources = data.get(f"{split}_sources", [])
        if sources or split.startswith("primary"):
            shards[split] = list_shard_sources(ROOT, sources, args.limit_shards, require_each=tabular)

    output = run_dir / "evaluation"
    summary = {
        "status": "OK", "run_dir": spec["run_dir"], "config": spec["config"],
        "shards_by_split": {k: len(v) for k, v in shards.items()},
        "model_path" if tabular else "checkpoint": relative_path(artifact, ROOT),
    }
    if tabular:
        model = joblib.load(artifact)
    else:
        settings = run_dir / "config_used.yaml"
        train = train_settings(config, load_yaml(settings) if settings.exists() else {})
        device = select_device(args.device or str(train.get("device", "auto")))
        batch_size = int(args.batch_size or train.get("batch_size", 4))
        model = load_model(artifact, dict(config.get("model", {})), device)
        training = load_json(run_dir / "metrics_summary.json")
        summary.update(device=str(device), batch_size=batch_size, limit_shards=args.limit_shards,
                       training_best_epoch=training.get("best_epoch"),
                       training_best_metric_name=training.get("best_metric_name"),
                       training_best_metric_value=training.get("best_metric_value"))

    rows = []
    for split, paths in shards.items():
        if tabular:
            scores = evaluate_tabular(model, paths, split, ignore, args.batch_pixels)
        else:
            scores = evaluate_segmentation(model, paths, split, device, batch_size, ignore)
        rows.append({"split": split, "threshold": THRESHOLD, **scores})

    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics_by_split_threshold_0p50.csv"
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    summary["threshold_0p50"] = rows
    summary["outputs"] = {"metrics_0p50": relative_path(metrics_path, ROOT)}
    if not tabular:
        figures = output / "figures"
        figures.mkdir(exist_ok=True)
        write_training_figures(run_dir / "training_log.csv", figures)
        examples = save_visual_examples(
            model, shards, figures / "examples", device, THRESHOLD,
            int(data.get("min_pos_pixels", 200)), int(data.get("min_neg_pixels", 200)),
            args.num_examples_per_type, args.seed,
        )
        pd.DataFrame(examples).to_csv(output / "visual_examples.csv", index=False)
        summary["outputs"]["figures_dir"] = relative_path(figures, ROOT)
    (output / "evaluation_summary.json").write_text(
        json.dumps(json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
