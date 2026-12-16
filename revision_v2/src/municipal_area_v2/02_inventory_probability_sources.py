from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import box

from common import MODEL_ORDER, load_municipal_reference, output_dir, probability_paths_by_model, repo_root
from common import require_v2_result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inventory canonical statewide probability tiles for municipal analysis.")
    parser.add_argument("--output-dir")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = repo_root()
    out = Path(args.output_dir).resolve() if args.output_dir else output_dir(root)
    require_v2_result(root, out)
    out.mkdir(parents=True, exist_ok=True)
    sources = probability_paths_by_model(root)
    municipalities = load_municipal_reference(root).to_crs(4326)
    municipal_bounds = box(*municipalities.total_bounds)
    rows = []
    for model in MODEL_ORDER:
        keyed = sources[model]
        metadata = []
        sample_min = np.inf
        sample_max = -np.inf
        finite_count = 0
        nodata_count = 0
        coverage_geometries = []
        for key, path in sorted(keyed.items()):
            with rasterio.open(path) as src:
                if src.count != 1:
                    raise ValueError(f"Expected one probability band: {path}")
                metadata.append(
                    (
                        str(src.crs),
                        src.width,
                        src.height,
                        src.dtypes[0],
                        src.nodata,
                        src.transform.a,
                        src.transform.e,
                    )
                )
                coverage_geometries.append(box(*src.bounds))
                windows = [
                    rasterio.windows.Window(0, 0, min(512, src.width), min(512, src.height)),
                    rasterio.windows.Window(
                        max(0, src.width // 2 - 256),
                        max(0, src.height // 2 - 256),
                        min(512, src.width),
                        min(512, src.height),
                    ),
                ]
                for window in windows:
                    values = src.read(1, window=window)
                    valid = np.isfinite(values)
                    if src.nodata is not None:
                        valid &= values != src.nodata
                    nodata_count += int((~valid).sum())
                    finite_count += int(valid.sum())
                    if valid.any():
                        sample_min = min(sample_min, float(values[valid].min()))
                        sample_max = max(sample_max, float(values[valid].max()))
        unique_meta = sorted(set(metadata), key=str)
        union_bounds = (
            min(geom.bounds[0] for geom in coverage_geometries),
            min(geom.bounds[1] for geom in coverage_geometries),
            max(geom.bounds[2] for geom in coverage_geometries),
            max(geom.bounds[3] for geom in coverage_geometries),
        )
        first = next(iter(keyed.values()))
        with rasterio.open(first) as src:
            crs = str(src.crs)
            width = src.width
            height = src.height
            dtype = src.dtypes[0]
            nodata = src.nodata
            resolution_x = abs(src.transform.a)
            resolution_y = abs(src.transform.e)
        rows.append(
            {
                "model": model,
                "probability_dir": str(first.parent),
                "tile_count": len(keyed),
                "unique_tile_keys": len(keyed),
                "duplicate_tile_keys": 0,
                "crs": crs,
                "width": width,
                "height": height,
                "dtype": dtype,
                "nodata": nodata,
                "resolution_x": resolution_x,
                "resolution_y": resolution_y,
                "sample_probability_min": sample_min,
                "sample_probability_max": sample_max,
                "sample_finite_pixels": finite_count,
                "sample_nodata_pixels": nodata_count,
                "probability_scale": "0_to_1_probability" if sample_min >= 0 and sample_max <= 1 else "review_required",
                "extent_left": union_bounds[0],
                "extent_bottom": union_bounds[1],
                "extent_right": union_bounds[2],
                "extent_top": union_bounds[3],
                "covers_municipal_bounds": box(*union_bounds).covers(municipal_bounds),
                "metadata_grid_variants": len(unique_meta),
                "notes": "Sigmoid/normalização não aplicados; valores lidos como probabilidades existentes.",
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "municipal_probability_sources.csv", index=False)
    print(frame[["model", "tile_count", "crs", "dtype", "probability_scale", "covers_municipal_bounds"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
