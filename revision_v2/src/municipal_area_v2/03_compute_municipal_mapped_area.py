from __future__ import annotations

import argparse
import contextlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from shapely.geometry import box
from tqdm import tqdm

from common import (
    MODEL_ORDER,
    geodesic_row_pixel_areas,
    load_municipal_reference,
    output_dir,
    probability_paths_by_model,
    repo_root,
    require_v2_result,
    scenario_thresholds,
    tile_nominal_bounds,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute municipal maize area directly from canonical probability tiles.")
    parser.add_argument("--output-dir")
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--limit-tiles", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def windows(width: int, height: int, size: int):
    for row in range(0, height, size):
        for col in range(0, width, size):
            yield Window(col, row, min(size, width - col), min(size, height - row))


def tile_core_mask(src: rasterio.DatasetReader, window: Window, key: str) -> np.ndarray:
    left, bottom, right, top = tile_nominal_bounds(key)
    transform = src.window_transform(window)
    cols = np.arange(int(window.width), dtype="float64") + 0.5
    rows = np.arange(int(window.height), dtype="float64") + 0.5
    xs = transform.c + cols * transform.a
    ys = transform.f + rows * transform.e
    return (ys[:, None] >= bottom) & (ys[:, None] < top) & (xs[None, :] >= left) & (xs[None, :] < right)


def validate_grids(opened: dict[str, rasterio.DatasetReader], key: str) -> rasterio.DatasetReader:
    reference = opened[MODEL_ORDER[0]]
    signature = (str(reference.crs), reference.width, reference.height, tuple(reference.transform))
    for model, src in opened.items():
        candidate = (str(src.crs), src.width, src.height, tuple(src.transform))
        if candidate != signature:
            raise ValueError(f"Grid mismatch for {model}, tile {key}")
        if src.count != 1:
            raise ValueError(f"Expected one probability band for {model}, tile {key}")
    return reference


def main() -> int:
    args = parse_args()
    root = repo_root()
    out = Path(args.output_dir).resolve() if args.output_dir else output_dir(root)
    require_v2_result(root, out)
    out.mkdir(parents=True, exist_ok=True)
    output_csv = out / "municipal_model_area_long.csv"
    if output_csv.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output_csv}")

    municipalities = load_municipal_reference(root)
    n_zones = len(municipalities)
    sources = probability_paths_by_model(root)
    scenarios = scenario_thresholds(root)
    tile_keys = sorted(next(iter(sources.values())).keys())
    if args.limit_tiles:
        tile_keys = tile_keys[: args.limit_tiles]

    area_acc = {
        (model, scenario): np.zeros(n_zones + 1, dtype="float64")
        for model in MODEL_ORDER
        for scenario in scenarios
    }
    pixel_acc = {
        (model, scenario): np.zeros(n_zones + 1, dtype="int64")
        for model in MODEL_ORDER
        for scenario in scenarios
    }
    valid_pixel_acc = {model: np.zeros(n_zones + 1, dtype="int64") for model in MODEL_ORDER}

    for key in tqdm(tile_keys, desc="Municipal probability integration", unit="tile"):
        with contextlib.ExitStack() as stack:
            opened = {model: stack.enter_context(rasterio.open(sources[model][key])) for model in MODEL_ORDER}
            reference = validate_grids(opened, key)
            zones_src = municipalities.to_crs(reference.crs)
            sindex = zones_src.sindex
            row_areas = geodesic_row_pixel_areas(reference)
            for window in windows(reference.width, reference.height, args.block_size):
                bounds = rasterio.windows.bounds(window, reference.transform)
                possible = list(sindex.intersection(bounds))
                if not possible:
                    continue
                sub = zones_src.iloc[possible]
                window_box = box(*bounds)
                sub = sub[sub.geometry.intersects(window_box)]
                if sub.empty:
                    continue
                zone_array = rasterize(
                    [(geometry, int(zone_id)) for geometry, zone_id in zip(sub.geometry, sub["_zone_id"])],
                    out_shape=(int(window.height), int(window.width)),
                    transform=reference.window_transform(window),
                    fill=0,
                    dtype="int32",
                    all_touched=False,
                )
                core = tile_core_mask(reference, window, key)
                in_zone = (zone_array > 0) & core
                if not in_zone.any():
                    continue
                row_weights = row_areas[
                    int(window.row_off) : int(window.row_off + window.height)
                ][:, None]
                pixel_weights = np.broadcast_to(row_weights, zone_array.shape)
                for model, src in opened.items():
                    probabilities = src.read(1, window=window)
                    valid = in_zone & np.isfinite(probabilities)
                    if src.nodata is not None:
                        valid &= probabilities != src.nodata
                    labels = zone_array[valid]
                    if labels.size:
                        valid_pixel_acc[model] += np.bincount(labels, minlength=n_zones + 1)
                    for scenario, model_thresholds in scenarios.items():
                        threshold = float(model_thresholds[model])
                        positive = valid & (probabilities >= threshold)
                        positive_labels = zone_array[positive]
                        if not positive_labels.size:
                            continue
                        pixel_acc[(model, scenario)] += np.bincount(positive_labels, minlength=n_zones + 1)
                        area_acc[(model, scenario)] += np.bincount(
                            positive_labels,
                            weights=pixel_weights[positive],
                            minlength=n_zones + 1,
                        )

    records = []
    for idx, municipality in municipalities.iterrows():
        zone = int(municipality["_zone_id"])
        pam = municipality["pam_planted_area_ha"]
        for model in MODEL_ORDER:
            probability_source = str(next(iter(sources[model].values())).parent)
            for scenario, model_thresholds in scenarios.items():
                mapped = float(area_acc[(model, scenario)][zone] / 10000.0)
                pam_available = pd.notna(pam) and municipality["pam_value_status"] != "invalid"
                difference = mapped - float(pam) if pam_available else np.nan
                relative = 100.0 * difference / float(pam) if pam_available and float(pam) > 0 else np.nan
                ratio = mapped / float(pam) if pam_available and float(pam) > 0 else np.nan
                records.append(
                    {
                        "municipality_code": municipality["municipality_code"],
                        "municipality_key": municipality["municipality_key"],
                        "municipality_name": municipality["municipality_name"],
                        "pam_planted_area_ha": pam,
                        "pam_value_status": municipality["pam_value_status"],
                        "model": model,
                        "scenario": scenario,
                        "threshold": float(model_thresholds[model]),
                        "mapped_area_ha": mapped,
                        "difference_ha": difference,
                        "absolute_error_ha": abs(difference) if pam_available else np.nan,
                        "relative_error_percent": relative,
                        "mapped_to_pam_ratio": ratio,
                        "probability_source": probability_source,
                        "valid_mapped_pixels": int(valid_pixel_acc[model][zone]),
                        "positive_pixels": int(pixel_acc[(model, scenario)][zone]),
                        "notes": "" if pam_available else "PAM municipal ausente; erro não calculado.",
                    }
                )
    result = pd.DataFrame(records)
    result.to_csv(output_csv, index=False)
    fixed = result[result["scenario"].eq("A_fixed_0p50")]
    wide_parts = []
    base = municipalities[["municipality_code", "municipality_key", "municipality_name", "pam_planted_area_ha", "pam_value_status"]].copy()
    wide_parts.append(base)
    for model in MODEL_ORDER:
        slug = model.lower().replace("+", "plus").replace("/", "_").replace(" ", "_").replace("-", "_")
        subset = fixed[fixed["model"].eq(model)].set_index("municipality_key")
        part = subset[["mapped_area_ha", "difference_ha", "relative_error_percent"]].rename(
            columns={column: f"{slug}_{column}" for column in ["mapped_area_ha", "difference_ha", "relative_error_percent"]}
        )
        wide_parts.append(base[["municipality_key"]].join(part, on="municipality_key").drop(columns="municipality_key"))
    wide = pd.concat(wide_parts, axis=1)
    wide.to_csv(out / "municipal_model_area_0p50_wide.csv", index=False)
    print(
        result.groupby(["model", "scenario"], sort=False)["mapped_area_ha"]
        .sum()
        .unstack("scenario")
        .to_string()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
