from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import rasterio
import yaml
from tqdm import tqdm

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import load_model_config

THRESHOLDS = (0.25, 0.40, 0.50, 0.70)
PIXEL_AREA_M2 = 900.0
COORD_RE = re.compile(r"(x[-+]?\d+(?:[p.]\d+)?_y[-+]?\d+(?:[p.]\d+)?)", re.I)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full-tile inference for tabular RF/XGBoost input25 models.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--paths", default="configs/paths.example.yaml")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--model-file", default="model.joblib")
    parser.add_argument("--limit-tiles", type=int, default=None)
    parser.add_argument("--batch-pixels", type=int, default=500000)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-dir-name", default="full_inference")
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


def tile_id(path: Path) -> str:
    matches = COORD_RE.findall(path.stem)
    return matches[-1].lower() if matches else path.stem


def output_profile(src: rasterio.DatasetReader, dtype: str, nodata: float | int) -> dict[str, Any]:
    return {
        "driver": "GTiff",
        "height": src.height,
        "width": src.width,
        "count": 1,
        "dtype": dtype,
        "crs": src.crs,
        "transform": src.transform,
        "nodata": nodata,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "deflate",
        "BIGTIFF": "IF_SAFER",
    }


def predict_proba_positive(model: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1].astype("float32", copy=False)
        return proba.reshape(-1).astype("float32", copy=False)
    pred = model.predict(x)
    return pred.astype("float32", copy=False)


def infer_tile(
    model: Any,
    input_path: Path,
    output_paths: dict[str, Path],
    scale: float,
    batch_pixels: int,
) -> dict[str, Any]:
    with rasterio.open(input_path) as src:
        array = src.read().astype("float32", copy=False)
        bands, height, width = array.shape
        # Statewide GeoTIFFs are uint16 in 0-10000 and must be normalized here.
        x_flat = array.reshape(bands, -1).T / scale

        probability_flat = np.zeros((x_flat.shape[0],), dtype="float32")
        for start in range(0, x_flat.shape[0], batch_pixels):
            stop = min(start + batch_pixels, x_flat.shape[0])
            probability_flat[start:stop] = predict_proba_positive(model, x_flat[start:stop])

        probability = probability_flat.reshape(height, width)

        with rasterio.open(output_paths["probability"], "w", **output_profile(src, "float32", -9999.0)) as dst:
            dst.write(probability, 1)
            dst.set_band_description(1, "milho_probability")

        row: dict[str, Any] = {"tile_id": tile_id(input_path), "input_path": relative_path(input_path, project_root())}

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
    root = project_root()
    config_path = resolve_path(root, args.config)
    run_dir = resolve_path(root, args.run_dir)
    model_path = run_dir / args.model_file

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    config = load_model_config(config_path, args.paths)
    data_cfg = dict(config.get("data", {}))
    input_dir = resolve_path(root, data_cfg["input_dir"])
    scale = float(data_cfg.get("scale_u16", 10000.0))

    inputs = sorted([p for p in input_dir.iterdir() if p.suffix.lower() in {".tif", ".tiff"}])
    if args.limit_tiles is not None:
        inputs = inputs[: args.limit_tiles]
    if not inputs:
        raise FileNotFoundError(f"No input GeoTIFFs found in {input_dir}")

    model = joblib.load(model_path)

    output_dir = run_dir / args.output_dir_name
    THRESHOLDS = {
    "0p25": "binary_thr_0p25",
    "0p40": "binary_thr_0p40",
    "0p50": "binary_thr_0p50",
    "0p70": "binary_thr_0p70",
    }
    directories = {
        "probability": output_dir / "probability",
        **{label: output_dir / folder for label, folder in THRESHOLDS.items()}
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    skipped = 0

    for input_path in tqdm(inputs, desc="Full-tile tabular inference", unit="tile"):
        name = f"{input_path.stem}_prediction.tif"
        output_paths = {key: directory / name for key, directory in directories.items()}

        if not args.overwrite and all(path.exists() for path in output_paths.values()):
            skipped += 1
            continue

        rows.append(
            infer_tile(
                model=model,
                input_path=input_path,
                output_paths=output_paths,
                scale=scale,
                batch_pixels=args.batch_pixels,
            )
        )

    pd.DataFrame(rows).to_csv(output_dir / "full_inference_area_by_tile.csv", index=False)

    summary = {
        "status": "OK",
        "config": relative_path(config_path, root),
        "run_dir": relative_path(run_dir, root),
        "model": relative_path(model_path, root),
        "n_inputs": len(inputs),
        "n_created": len(rows),
        "n_skipped_existing": skipped,
        "thresholds": list(THRESHOLDS),
        "batch_pixels": args.batch_pixels,
    }
    (output_dir / "full_inference_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
