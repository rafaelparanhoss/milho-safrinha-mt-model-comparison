from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window, from_bounds

PIXEL_AREA_M2 = 900.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mosaic binary outputs from experimental full-tile inference.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir-name", default="full_inference")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def mosaic(label: str, paths: list[Path], binary_path: Path, masked_path: Path) -> dict[str, Any]:
    with rasterio.open(paths[0]) as first:
        crs, xres, yres = first.crs, abs(first.transform.a), abs(first.transform.e)
    bounds = []
    for path in paths:
        with rasterio.open(path) as src:
            if src.crs != crs:
                raise ValueError(f"CRS mismatch: {path}")
            bounds.append(src.bounds)
    left, bottom = min(b.left for b in bounds), min(b.bottom for b in bounds)
    right, top = max(b.right for b in bounds), max(b.top for b in bounds)
    width, height = math.ceil((right - left) / xres), math.ceil((top - bottom) / yres)
    transform = from_origin(left, top, xres, yres)
    profile = {
        "driver": "GTiff", "height": height, "width": width, "count": 1, "dtype": "uint8",
        "crs": crs, "transform": transform, "tiled": True, "blockxsize": 512, "blockysize": 512,
        "compress": "deflate", "BIGTIFF": "IF_SAFER",
    }
    with rasterio.open(binary_path, "w", **profile, nodata=255) as binary, rasterio.open(masked_path, "w", **profile, nodata=0) as masked:
        for _, window in binary.block_windows(1):
            binary.write(np.full((window.height, window.width), 255, dtype="uint8"), 1, window=window)
            masked.write(np.zeros((window.height, window.width), dtype="uint8"), 1, window=window)
        for path in paths:
            with rasterio.open(path) as src:
                window = from_bounds(*src.bounds, transform=transform).round_offsets().round_lengths()
                array = src.read(1)
                binary.write(array, 1, window=window)
                masked.write((array == 1).astype("uint8"), 1, window=window)
    positive = 0
    unique: set[int] = set()
    with rasterio.open(binary_path) as src:
        for _, window in src.block_windows(1):
            array = src.read(1, window=window)
            positive += int((array == 1).sum())
            unique.update(int(v) for v in np.unique(array))
    return {
        "threshold": label, "n_tiles": len(paths), "positive_pixels": positive,
        "area_ha": positive * PIXEL_AREA_M2 / 10000.0, "unique_values": sorted(unique),
        "binary_mosaic": str(binary_path), "masked_mosaic": str(masked_path),
        "crs": str(crs), "bounds": [left, bottom, right, top], "width": width, "height": height,
    }


def discover_binary_thresholds(inference_dir: Path) -> list[tuple[str, Path]]:
    thresholds: list[tuple[str, Path]] = []
    for folder in sorted(inference_dir.glob("binary_thr_0p50")):
        if not folder.is_dir():
            continue
        label = folder.name.replace("binary_thr_", "", 1)
        if list(folder.glob("*.tif")):
            thresholds.append((label, folder))
    return thresholds


def main() -> int:
    args = parse_args()
    run_dir = resolve(root(), args.run_dir)
    inference_dir, output_dir = run_dir / args.output_dir_name, run_dir / args.output_dir_name / "mosaics"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, folder in discover_binary_thresholds(inference_dir):
        paths = sorted(folder.glob("*.tif"))
        binary = output_dir / f"{run_dir.name}_binary_thr_{label}_mosaic.tif"
        masked = output_dir / f"{run_dir.name}_milho_thr_{label}_masked.tif"
        if binary.exists() and masked.exists() and not args.overwrite:
            print(f"Skipping existing: {binary.name}")
            continue
        rows.append(mosaic(label, paths, binary, masked))
    pd.DataFrame(rows).to_csv(output_dir / "mosaic_area_summary.csv", index=False)
    (output_dir / "mosaic_summary.json").write_text(json.dumps({"status": "OK", "results": rows}, indent=2), encoding="utf-8")
    print(f"Mosaics written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
