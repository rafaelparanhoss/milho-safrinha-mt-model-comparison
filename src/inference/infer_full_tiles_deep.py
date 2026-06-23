from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
import torch
import yaml
from rasterio.windows import Window
from tqdm import tqdm

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models import build_model
from common import load_model_config

THRESHOLDS = (0.50, 0.70)
PIXEL_AREA_M2 = 900.0
COORD_RE = re.compile(r"(x[-+]?\d+(?:[p.]\d+)?_y[-+]?\d+(?:[p.]\d+)?)", re.I)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full-tile inference for a factory-registered experimental model.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--paths", default="configs/paths.example.yaml")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", default="checkpoint_best.pt")
    parser.add_argument("--limit-tiles", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device")
    parser.add_argument("--tile-stride", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-dir-name", default="full_inference")
    return parser.parse_args()


def root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def rel(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def tile_id(path: Path) -> str:
    matches = COORD_RE.findall(path.stem)
    return matches[-1].lower() if matches else path.stem


def starts(length: int, size: int, stride: int) -> list[int]:
    values = list(range(0, max(length - size + 1, 1), stride))
    last = max(length - size, 0)
    if not values or values[-1] != last:
        values.append(last)
    return values


def output_profile(src: rasterio.DatasetReader, dtype: str, nodata: float | int) -> dict[str, Any]:
    return {
        "driver": "GTiff", "height": src.height, "width": src.width, "count": 1,
        "dtype": dtype, "crs": src.crs, "transform": src.transform, "nodata": nodata,
        "tiled": True, "blockxsize": 512, "blockysize": 512, "compress": "deflate",
        "BIGTIFF": "IF_SAFER",
    }


def infer_tile(
    model: torch.nn.Module,
    input_path: Path,
    output_paths: dict[str, Path],
    device: torch.device,
    patch_size: int,
    stride: int,
    batch_size: int,
    scale: float,
) -> dict[str, Any]:
    with rasterio.open(input_path) as src:
        rows, cols = starts(src.height, patch_size, stride), starts(src.width, patch_size, stride)
        prob_sum = np.zeros((src.height, src.width), dtype="float32")
        prob_count = np.zeros((src.height, src.width), dtype="uint16")
        pending: list[tuple[int, int, np.ndarray]] = []

        def flush() -> None:
            if not pending:
                return
            batch = np.stack([item[2] for item in pending])
            tensor = torch.from_numpy(batch).to(device)
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                probabilities = torch.sigmoid(model(tensor)).squeeze(1).float().cpu().numpy()
            for (row, col, _), probability in zip(pending, probabilities):
                height = min(patch_size, src.height - row)
                width = min(patch_size, src.width - col)
                prob_sum[row:row + height, col:col + width] += probability[:height, :width]
                prob_count[row:row + height, col:col + width] += 1
            pending.clear()

        for row in rows:
            for col in cols:
                window = Window(col, row, min(patch_size, src.width - col), min(patch_size, src.height - row))
                array = src.read(window=window, boundless=True, fill_value=0, out_shape=(src.count, patch_size, patch_size)).astype("float32")
                pending.append((row, col, array / scale))
                if len(pending) >= batch_size:
                    flush()
        flush()
        probability = prob_sum / np.maximum(prob_count, 1)
        with rasterio.open(output_paths["probability"], "w", **output_profile(src, "float32", -9999.0)) as dst:
            dst.write(probability, 1)
            dst.set_band_description(1, "milho_probability")
        row: dict[str, Any] = {"tile_id": tile_id(input_path), "input_path": rel(input_path, root())}
        for threshold in THRESHOLDS:
            label = f"{threshold:.2f}".replace(".", "p")
            binary = (probability >= threshold).astype("uint8")
            with rasterio.open(output_paths[label], "w", **output_profile(src, "uint8", 255)) as dst:
                dst.write(binary, 1)
                dst.set_band_description(1, f"milho_binary_thr_{threshold:.2f}")
            count = int(binary.sum())
            row[f"positive_pixels_thr_{label}"] = count
            row[f"area_ha_thr_{label}"] = count * PIXEL_AREA_M2 / 10000.0
            row[f"fraction_positive_thr_{label}"] = count / binary.size
        return row


def main() -> int:
    args = parse_args()
    base = root()
    config_path, run_dir = resolve(base, args.config), resolve(base, args.run_dir)
    config = load_model_config(config_path, args.paths)
    checkpoint_path = run_dir / args.checkpoint
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    data_cfg, model_cfg, train_cfg = config["data"], config["model"], config["train"]
    input_dir = resolve(base, data_cfg["input_dir"])
    inputs = sorted([p for p in input_dir.iterdir() if p.suffix.lower() in {".tif", ".tiff"}])
    if args.limit_tiles:
        inputs = inputs[:args.limit_tiles]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(model_cfg).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.eval()
    patch_size = int(train_cfg.get("patch_size", 256))
    stride = int(args.tile_stride or patch_size)
    batch_size = int(args.batch_size or train_cfg.get("batch_size", 2))
    scale = float(data_cfg.get("scale_u16", 10000.0))
    output_dir = run_dir / args.output_dir_name
    directories = {
        "probability": output_dir / "probability",
        "0p50": output_dir / "binary_thr_0p50",
        "0p70": output_dir / "binary_thr_0p70",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    rows = []
    skipped = 0
    for input_path in tqdm(inputs, desc="Full-tile inference", unit="tile"):
        name = f"{input_path.stem}_prediction.tif"
        paths = {key: directory / name for key, directory in directories.items()}
        if not args.overwrite and all(path.exists() for path in paths.values()):
            skipped += 1
            continue
        rows.append(infer_tile(model, input_path, paths, device, patch_size, stride, batch_size, scale))
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "full_inference_area_by_tile.csv", index=False)
    summary = {
        "status": "OK", "config": rel(config_path, base), "run_dir": rel(run_dir, base),
        "checkpoint": rel(checkpoint_path, base), "device": str(device), "n_inputs": len(inputs),
        "n_created": len(rows), "n_skipped_existing": skipped, "thresholds": list(THRESHOLDS),
        "patch_size": patch_size, "tile_stride": stride, "batch_size": batch_size,
    }
    (output_dir / "full_inference_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
