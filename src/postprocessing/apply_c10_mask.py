from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import load_yaml

PIXEL_AREA_M2 = 900.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply C10 agricultural mask to experimental inference mosaics.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--paths", default="configs/paths.example.yaml")
    parser.add_argument("--c10-dir", default=None)
    parser.add_argument("--output-dir-name", default="full_inference")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def profile(reference: rasterio.DatasetReader) -> dict[str, Any]:
    return {
        "driver": "GTiff", "height": reference.height, "width": reference.width, "count": 1,
        "dtype": "uint8", "crs": reference.crs, "transform": reference.transform, "nodata": 0,
        "tiled": True, "blockxsize": 512, "blockysize": 512, "compress": "deflate",
        "BIGTIFF": "IF_SAFER",
    }


def initialize(path: Path, reference: rasterio.DatasetReader) -> None:
    with rasterio.open(path, "w", **profile(reference)) as dst:
        for _, window in dst.block_windows(1):
            dst.write(np.zeros((window.height, window.width), dtype="uint8"), 1, window=window)


def align_c10(c10_paths: list[Path], reference_path: Path, output_path: Path) -> int:
    with rasterio.open(reference_path) as reference:
        initialize(output_path, reference)
        with rasterio.open(output_path, "r+") as dst:
            for path in c10_paths:
                with rasterio.open(path) as src:
                    bounds = transform_bounds(src.crs, reference.crs, *src.bounds, densify_pts=21)
                    clipped = (
                        max(bounds[0], reference.bounds.left), max(bounds[1], reference.bounds.bottom),
                        min(bounds[2], reference.bounds.right), min(bounds[3], reference.bounds.top),
                    )
                    if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
                        continue
                    window = from_bounds(*clipped, transform=reference.transform).round_offsets().round_lengths()
                    window = window.intersection(rasterio.windows.Window(0, 0, reference.width, reference.height))
                    target = np.zeros((int(window.height), int(window.width)), dtype="uint8")
                    reproject(
                        source=rasterio.band(src, 1), destination=target, src_transform=src.transform,
                        src_crs=src.crs, dst_transform=reference.window_transform(window),
                        dst_crs=reference.crs, resampling=Resampling.nearest, src_nodata=src.nodata, dst_nodata=0,
                    )
                    current = dst.read(1, window=window)
                    dst.write(np.maximum(current, (target > 0).astype("uint8")), 1, window=window)
    pixels = 0
    with rasterio.open(output_path) as src:
        for _, window in src.block_windows(1):
            pixels += int((src.read(1, window=window) == 1).sum())
    return pixels


def apply_mask(prediction_path: Path, c10_path: Path, output_path: Path) -> tuple[int, int]:
    raw_pixels = masked_pixels = 0
    with rasterio.open(prediction_path) as prediction, rasterio.open(c10_path) as c10:
        with rasterio.open(output_path, "w", **profile(prediction)) as dst:
            for _, window in prediction.block_windows(1):
                pred = prediction.read(1, window=window)
                mask = c10.read(1, window=window)
                out = ((pred == 1) & (mask == 1)).astype("uint8")
                raw_pixels += int((pred == 1).sum())
                masked_pixels += int(out.sum())
                dst.write(out, 1, window=window)
    return raw_pixels, masked_pixels


def main() -> int:
    args = parse_args()
    base, run_dir = root(), resolve(root(), args.run_dir)
    mosaic_dir = run_dir / args.output_dir_name / "mosaics"
    output_dir = mosaic_dir / "c10_masked"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = sorted(mosaic_dir.glob(f"{run_dir.name}_binary_thr_*_mosaic.tif"))
    if not predictions:
        raise FileNotFoundError(f"No binary mosaics found in {mosaic_dir}")
    c10_path = output_dir / "c10_agri_mask_aligned.tif"
    common_paths = load_yaml(args.paths)
    c10_dir = args.c10_dir or common_paths["c10_mask_dir"]
    c10_sources = sorted(resolve(base, c10_dir).glob("*.tif"))
    if not c10_sources:
        raise FileNotFoundError("No C10 tiles found")
    if args.overwrite or not c10_path.exists():
        c10_pixels = align_c10(c10_sources, predictions[0], c10_path)
    else:
        with rasterio.open(c10_path) as src:
            c10_pixels = sum(int((src.read(1, window=w) == 1).sum()) for _, w in src.block_windows(1))
    rows = []
    for prediction in predictions:
        label = prediction.stem.split("_binary_thr_", 1)[1].split("_mosaic", 1)[0]
        output = output_dir / f"{run_dir.name}_milho_thr_{label}_c10masked.tif"
        if output.exists() and not args.overwrite:
            print(f"Skipping existing: {output.name}")
            continue
        raw, masked = apply_mask(prediction, c10_path, output)
        rows.append({
            "threshold": label, "raw_positive_pixels": raw, "raw_area_ha": raw * PIXEL_AREA_M2 / 10000.0,
            "c10_positive_pixels": masked, "c10_area_ha": masked * PIXEL_AREA_M2 / 10000.0,
            "output": str(output),
        })
    summary = {"status": "OK", "c10_pixels": c10_pixels, "c10_area_ha": c10_pixels * PIXEL_AREA_M2 / 10000.0, "results": rows}
    pd.DataFrame(rows).to_csv(output_dir / "c10_masked_area_summary.csv", index=False)
    (output_dir / "c10_masked_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
