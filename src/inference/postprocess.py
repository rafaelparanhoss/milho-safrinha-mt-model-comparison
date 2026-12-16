from __future__ import annotations

from rasterio.transform import from_origin
from src.utils.raster import geodesic_row_pixel_areas

import json
import math
import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window, from_bounds

THRESHOLD_PATTERN = re.compile(r"_thr_(0p\d+)_")


PIXEL_AREA_M2 = 900.0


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


def mosaic_tiles(run_dir: Path, inference_dir: Path, overwrite: bool) -> int:
    paths = sorted((inference_dir / "binary_thr_0p50").glob("*.tif"))
    if not paths:
        raise FileNotFoundError(f"No binary tiles in {inference_dir}")
    output_dir = inference_dir / "mosaics"
    output_dir.mkdir(parents=True, exist_ok=True)
    binary = output_dir / f"{run_dir.name}_binary_thr_0p50_mosaic.tif"
    masked = output_dir / f"{run_dir.name}_milho_thr_0p50_masked.tif"
    if binary.exists() and masked.exists() and not overwrite:
        print(f"Skipping existing: {binary.name}")
        return 0
    rows = [mosaic("0p50", paths, binary, masked)]
    pd.DataFrame(rows).to_csv(output_dir / "mosaic_area_summary.csv", index=False)
    (output_dir / "mosaic_summary.json").write_text(json.dumps({"status": "OK", "results": rows}, indent=2), encoding="utf-8")
    print(f"Mosaics written to {output_dir}")
    return 0


def threshold_label(path: Path) -> str:
    match = THRESHOLD_PATTERN.search(path.name)
    if not match:
        raise ValueError(f"Could not extract threshold from {path.name}")
    return match.group(1)


def clipped_window(src: rasterio.DatasetReader, bounds: tuple[float, float, float, float]) -> Window:
    raw = from_bounds(*bounds, transform=src.transform)
    col0 = max(0, math.floor(raw.col_off))
    row0 = max(0, math.floor(raw.row_off))
    col1 = min(src.width, math.ceil(raw.col_off + raw.width))
    row1 = min(src.height, math.ceil(raw.row_off + raw.height))
    if col0 >= col1 or row0 >= row1:
        raise ValueError("Boundary does not intersect the source raster.")
    return Window(col0, row0, col1 - col0, row1 - row0)


def output_profile(src: rasterio.DatasetReader, window: Window, nodata: int) -> dict[str, Any]:
    return {
        "driver": "GTiff",
        "height": int(window.height),
        "width": int(window.width),
        "count": 1,
        "dtype": "uint8",
        "crs": src.crs,
        "transform": src.window_transform(window),
        "nodata": nodata,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "deflate",
        "BIGTIFF": "IF_SAFER",
    }


def create_boundary_mask(
    reference_path: Path,
    output_path: Path,
    geometry: Any,
    geometry_bounds: tuple[float, float, float, float],
) -> None:
    with rasterio.open(reference_path) as src:
        crop_window = clipped_window(src, geometry_bounds)
        with rasterio.open(output_path, "w", **output_profile(src, crop_window, 0)) as dst:
            for _, window in dst.block_windows(1):
                inside = rasterize(
                    [(geometry, 1)],
                    out_shape=(int(window.height), int(window.width)),
                    transform=dst.window_transform(window),
                    fill=0,
                    dtype="uint8",
                )
                dst.write(inside, 1, window=window)


def clip_raster(source_path: Path, output_path: Path, boundary_mask_path: Path, masked: bool) -> None:
    with rasterio.open(source_path) as src, rasterio.open(boundary_mask_path) as boundary_mask:
        crop_window = from_bounds(*boundary_mask.bounds, transform=src.transform).round_offsets().round_lengths()
        crop_window = crop_window.intersection(Window(0, 0, src.width, src.height))
        if int(crop_window.width) != boundary_mask.width or int(crop_window.height) != boundary_mask.height:
            raise ValueError(f"Boundary-mask grid does not align with source raster: {source_path}")
        nodata = 0 if masked else 255
        with rasterio.open(output_path, "w", **output_profile(src, crop_window, nodata)) as dst:
            for _, out_window in dst.block_windows(1):
                src_window = Window(
                    crop_window.col_off + out_window.col_off,
                    crop_window.row_off + out_window.row_off,
                    out_window.width,
                    out_window.height,
                )
                values = src.read(1, window=src_window)
                inside = boundary_mask.read(1, window=out_window)
                if masked:
                    clipped = ((values == 1) & (inside == 1)).astype("uint8")
                else:
                    clipped = np.full(values.shape, 255, dtype="uint8")
                    clipped[(inside == 1) & (values != src.nodata)] = 0
                    clipped[(inside == 1) & (values == 1)] = 1
                dst.write(clipped, 1, window=out_window)


def measure(path: Path) -> tuple[int, float, str]:
    pixels = 0
    area_m2 = 0.0
    with rasterio.open(path) as src:
        row_areas = geodesic_row_pixel_areas(src)
        for _, window in src.block_windows(1):
            values = src.read(1, window=window)
            counts = (values == 1).sum(axis=1)
            row0 = int(window.row_off)
            row1 = row0 + int(window.height)
            pixels += int(counts.sum())
            area_m2 += float(np.dot(counts, row_areas[row0:row1]))
    return pixels, area_m2 / 10_000.0, "row_weighted_geodesic_wgs84"


def write_reports(
    output_dir: Path,
    csv_name: str,
    json_name: str,
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> None:
    pd.DataFrame(rows).to_csv(output_dir / csv_name, index=False)
    payload = {**metadata, "results": rows}
    (output_dir / json_name).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def clip_state(run_dir: Path, inference_dir: Path, boundary_path: Path,
               reference_area_ha: float, overwrite: bool) -> int:
    if not boundary_path.exists():
        raise FileNotFoundError(f"Boundary not found: {boundary_path}")

    mosaic_dir = inference_dir / "mosaics"
    binary_inputs = sorted(mosaic_dir.glob(f"{run_dir.name}_binary_thr_0p50_mosaic.tif"))
    if not binary_inputs:
        raise FileNotFoundError(f"No binary mosaics found in {mosaic_dir}")

    boundary = gpd.read_file(boundary_path)
    if boundary.empty or boundary.crs is None:
        raise ValueError("Boundary must contain at least one geometry and have a CRS.")
    boundary = boundary[~boundary.geometry.is_empty & boundary.geometry.notna()].copy()
    if boundary.empty:
        raise ValueError("Boundary has no usable geometries.")
    boundary_crs = str(boundary.crs)

    with rasterio.open(binary_inputs[0]) as reference:
        mosaic_crs = str(reference.crs)
        boundary_on_grid = boundary.to_crs(reference.crs)
    geometry = boundary_on_grid.geometry.union_all()
    geometry_bounds = tuple(float(value) for value in geometry.bounds)

    mt_dir = mosaic_dir / "mt_clipped"
    mt_dir.mkdir(parents=True, exist_ok=True)
    boundary_mask_path = mt_dir / "mt_boundary_mask_aligned.tif"
    if overwrite or not boundary_mask_path.exists():
        create_boundary_mask(binary_inputs[0], boundary_mask_path, geometry, geometry_bounds)
    else:
        print(f"Skipping existing: {boundary_mask_path.name}")

    raw_rows: list[dict[str, Any]] = []
    for source in binary_inputs:
        label = threshold_label(source)
        output = mt_dir / f"{run_dir.name}_milho_thr_{label}_mt.tif"
        if overwrite or not output.exists():
            clip_raster(source, output, boundary_mask_path, masked=False)
        else:
            print(f"Skipping existing: {output.name}")
        pixels, area_ha, method = measure(output)
        difference = area_ha - reference_area_ha
        raw_rows.append(
            {
                "threshold": label,
                "area_ha_mt": area_ha,
                "pixel_count_class_1": pixels,
                "reference_area_ha": reference_area_ha,
                "difference_to_reference_ha": difference,
                "difference_to_reference_percent": difference / reference_area_ha * 100.0,
                "crs": mosaic_crs,
                "pixel_area_method": method,
                "path": str(output),
            }
        )

    metadata = {
        "status": "OK",
        "run_dir": str(run_dir),
        "boundary": str(boundary_path),
        "boundary_crs": boundary_crs,
        "mosaic_crs": mosaic_crs,
        "thresholds": [row["threshold"] for row in raw_rows],
    }
    write_reports(mt_dir, "mt_clipped_area_summary.csv", "mt_clipped_area_summary.json", raw_rows, metadata)
    print(json.dumps({**metadata, "raw_mt": raw_rows}, indent=2))
    return 0
