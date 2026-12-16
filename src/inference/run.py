from __future__ import annotations

from src.utils.files import ROOT, resolve_path, relative_path, load_yaml
from src.utils.raster import tile_id, output_profile

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.windows import Window
from tqdm import tqdm


from src.models.catalog import REPORT_ORDER
from src.models.factory import build_model, predict_proba_positive
from src.inference.postprocess import PIXEL_AREA_M2, clip_state, mosaic_tiles


def write_prediction(src, input_path, output_paths, probability):
    with rasterio.open(output_paths["probability"], "w", **output_profile(src, "float32", -9999.0)) as dst:
        dst.write(probability, 1)
        dst.set_band_description(1, "milho_probability")
    row: dict[str, Any] = {"tile_id": tile_id(input_path), "input_path": relative_path(input_path, ROOT)}
    threshold = 0.50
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


def starts(length: int, size: int, stride: int) -> list[int]:
    values = list(range(0, max(length - size + 1, 1), stride))
    last = max(length - size, 0)
    if not values or values[-1] != last:
        values.append(last)
    return values


def predict_segmentation(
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
        return write_prediction(src, input_path, output_paths, probability)


def predict_tabular(
    model: Any,
    input_path: Path,
    output_paths: dict[str, Path],
    scale: float,
    batch_pixels: int,
) -> dict[str, Any]:
    with rasterio.open(input_path) as src:
        array = src.read().astype("float32", copy=False)
        bands, height, width = array.shape
        x_flat = array.reshape(bands, -1).T / scale

        probability_flat = np.zeros((x_flat.shape[0],), dtype="float32")
        for start in range(0, x_flat.shape[0], batch_pixels):
            stop = min(start + batch_pixels, x_flat.shape[0])
            probability_flat[start:stop] = predict_proba_positive(model, x_flat[start:stop])

        probability = probability_flat.reshape(height, width)
        return write_prediction(src, input_path, output_paths, probability)


def run_stage(slug: str, stage: str, overwrite: bool) -> int:
    cfg = load_yaml(ROOT / "configs/inference.yaml")
    if cfg["threshold"] != 0.5:
        raise ValueError("The benchmark requires threshold 0.50")
    spec = cfg["models"][slug]
    run_dir = ROOT / spec["run_dir"]
    output_dir = ROOT / cfg["inference_root"] / slug
    if stage == "mosaic":
        return mosaic_tiles(run_dir, output_dir, overwrite)
    if stage == "clip":
        return clip_state(run_dir, output_dir, ROOT / cfg["boundary"], cfg["reference_area_ha"], overwrite)

    artifact = run_dir / spec["artifact"]
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    config = load_yaml(ROOT / spec["config"])
    data_cfg = config["data"]
    input_dir = resolve_path(ROOT, data_cfg["input_dir"])
    inputs = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in {".tif", ".tiff"})
    if not inputs:
        raise FileNotFoundError(f"No input GeoTIFFs found in {input_dir}")

    tabular = spec["family"] == "tabular"
    if tabular:
        model = joblib.load(artifact)
        batch_pixels = 500000
        details = {"model": relative_path(artifact, ROOT), "batch_pixels": batch_pixels}
    else:
        train_cfg = config["train"]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(config["model"]).to(device)
        checkpoint = torch.load(artifact, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
        model.eval()
        patch_size = int(train_cfg.get("patch_size", 256))
        stride = patch_size
        batch_size = int(train_cfg.get("batch_size", 2))
        details = {
            "checkpoint": relative_path(artifact, ROOT), "device": str(device),
            "patch_size": patch_size, "tile_stride": stride, "batch_size": batch_size,
        }
    scale = float(data_cfg.get("scale_u16", 10000.0))
    directories = {
        "probability": output_dir / "probability",
        "0p50": output_dir / "binary_thr_0p50",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    rows = []
    skipped = 0
    for input_path in tqdm(inputs, desc="Full-tile inference", unit="tile"):
        name = f"{input_path.stem}_prediction.tif"
        paths = {key: directory / name for key, directory in directories.items()}
        if not overwrite and all(path.exists() for path in paths.values()):
            skipped += 1
            continue
        if tabular:
            rows.append(predict_tabular(model, input_path, paths, scale, batch_pixels))
        else:
            rows.append(predict_segmentation(model, input_path, paths, device, patch_size, stride, batch_size, scale))
    if rows:
        pd.DataFrame(rows).to_csv(output_dir / "full_inference_area_by_tile.csv", index=False)
    summary = {
        "status": "OK", "config": spec["config"], "run_dir": spec["run_dir"], **details,
        "n_inputs": len(inputs), "n_created": len(rows), "n_skipped_existing": skipped, "thresholds": [0.50],
    }
    (output_dir / "full_inference_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a benchmark stage for one model at threshold 0.50.")
    parser.add_argument("--stage", default="map", choices=("infer", "mosaic", "clip", "map"))
    parser.add_argument("--model", required=True, choices=REPORT_ORDER)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stages = ("infer", "mosaic", "clip") if args.stage == "map" else (args.stage,)
    for stage in stages:
        status = run_stage(args.model, stage, args.overwrite)
        if status:
            return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
