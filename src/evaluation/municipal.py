"""Compute municipal areas and compare them with planted area in PAM."""
from __future__ import annotations

import argparse
import contextlib
import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy import stats
from shapely.geometry import box
from tqdm import tqdm

from src.utils.files import ROOT, load_yaml
from src.utils.raster import geodesic_row_pixel_areas
from src.models.catalog import MODEL_ORDER, MODEL_SLUG
PAM_STATE_AREA_HA = 7_357_929.0
TILE_RE = re.compile(r"(x-?\d+p\d+_y-?\d+p\d+)", re.IGNORECASE)
TILE_COORD_RE = re.compile(r"x(-?\d+)p(\d+)_y(-?\d+)p(\d+)", re.IGNORECASE)


def output_dir(root: Path) -> Path:
    path = root / "outputs/benchmark/results/municipal_area"
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_config_path(root: Path) -> Path:
    return root / "configs/municipal.yaml"


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_Sem registros._"
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if pd.isna(value):
                values.append("")
            elif isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def tile_key(path: Path) -> str:
    match = TILE_RE.search(path.stem)
    if not match:
        raise ValueError(f"Spatial tile key not found in filename: {path.name}")
    return match.group(1).lower()


def tile_nominal_bounds(key: str) -> tuple[float, float, float, float]:
    match = TILE_COORD_RE.fullmatch(key)
    if not match:
        raise ValueError(f"Invalid tile key: {key}")
    x_sign = -1 if match.group(1).startswith("-") else 1
    y_sign = -1 if match.group(3).startswith("-") else 1
    x = float(match.group(1)) + x_sign * float(f"0.{match.group(2)}")
    y = float(match.group(3)) + y_sign * float(f"0.{match.group(4)}")
    return x, y, x + 1.0, y + 1.0


def threshold_label(threshold: float) -> str:
    return f"{threshold:.2f}".replace(".", "p")


def load_municipal_reference(root: Path) -> gpd.GeoDataFrame:
    source = root / "data/vector/MT_Join_2023.shp"
    if not source.exists():
        raise FileNotFoundError(source)
    municipalities = gpd.read_file(source).reset_index(drop=True)
    required = {"NM_MUN", "mt_join_ar", "geometry"}
    missing_fields = required - set(municipalities.columns)
    if missing_fields:
        raise KeyError(f"Required 2023 municipal fields not found: {sorted(missing_fields)}")
    if len(municipalities) != 141:
        raise ValueError(f"Expected 141 municipalities for 2023, found {len(municipalities)}")
    if municipalities["NM_MUN"].duplicated().any():
        raise ValueError("Municipality names are not unique in the 2023 source.")
    names = set(municipalities["NM_MUN"].astype(str))
    required_names = {"Rondolândia", "Sorriso", "Nova Ubiratã"}
    if "Boa Esperança do Norte" in names or not required_names.issubset(names):
        raise ValueError("The municipal source failed the mandatory 2023 territorial gate.")
    if municipalities.geometry.isna().any() or municipalities.geometry.is_empty.any():
        raise ValueError("The 2023 municipal source contains missing or empty geometries.")
    municipalities["municipality_code"] = pd.Series(pd.NA, index=municipalities.index, dtype="string")
    municipalities["municipality_name"] = municipalities["NM_MUN"].astype(str)
    municipalities["municipality_key"] = municipalities["municipality_name"]
    municipalities["pam_planted_area_ha"] = pd.to_numeric(municipalities["mt_join_ar"], errors="coerce")
    values = municipalities["pam_planted_area_ha"]
    municipalities["pam_value_status"] = np.select(
        [values.isna(), values.lt(0), values.eq(0), values.gt(0)],
        ["missing", "invalid", "valid_zero", "valid_positive"],
        default="invalid",
    )
    municipalities["geometry_valid"] = municipalities.geometry.is_valid
    municipalities["geometry_area"] = municipalities.to_crs("ESRI:102033").geometry.area / 10000.0
    municipalities["_zone_id"] = np.arange(1, len(municipalities) + 1, dtype="int32")
    municipalities["notes"] = ""
    return municipalities


def scenario_thresholds(root: Path) -> dict[str, dict[str, float]]:
    config = load_yaml(default_config_path(root))
    scenarios = config.get("scenarios", {})
    if set(scenarios) != {"A_fixed_0p50"}:
        raise ValueError("benchmark municipal analysis is restricted to the fixed 0.50 scenario.")
    fixed = scenarios["A_fixed_0p50"]
    if set(fixed) != set(MODEL_ORDER) or any(float(value) != 0.50 for value in fixed.values()):
        raise ValueError("benchmark municipal scenario must contain all models at threshold 0.50.")
    return {"A_fixed_0p50": {model: float(value) for model, value in fixed.items()}}


def threshold_audit_models(root: Path) -> dict[str, dict[str, Any]]:
    config = load_yaml(default_config_path(root))
    models = config.get("models", {})
    if set(models) != set(MODEL_ORDER):
        raise ValueError("benchmark municipal config must contain the seven canonical models.")
    for model, info in models.items():
        directory = require_benchmark_source(root, root / info["probability_dir"])
        expected = (root / "outputs/benchmark/inference" / MODEL_SLUG[model] / "probability").resolve()
        if directory != expected:
            raise ValueError(f"Non-benchmark probability source rejected for {model}: {directory}")
    return models


def require_benchmark_source(root: Path, path: Path) -> Path:
    resolved = path.resolve()
    # Check against the lexical benchmark root as well, to reject redirected directories.
    allowed = root.resolve() / "outputs/benchmark"
    configs = root.resolve() / "configs/models"
    valid_config = resolved in {configs / f"{slug}.yaml" for slug in MODEL_SLUG.values()}
    if not (resolved.is_relative_to(allowed) or valid_config):
        raise ValueError(f"Non-benchmark model result rejected: {path} -> {resolved}")
    return resolved


def validate_municipal_rows(root: Path, frame: pd.DataFrame) -> None:
    models = threshold_audit_models(root)
    if set(frame["model"]) != set(MODEL_ORDER):
        raise ValueError("Municipal rows must contain the seven benchmark models.")
    if not frame["threshold"].eq(0.50).all() or not frame["scenario"].eq("A_fixed_0p50").all():
        raise ValueError("Only the fixed 0.50 municipal scenario is allowed.")
    reference = load_municipal_reference(root).set_index("municipality_key")
    for model, group in frame.groupby("model"):
        if len(group) != 141 or group["municipality_key"].duplicated().any():
            raise ValueError(f"Invalid municipal coverage: {model}")
        expected = require_benchmark_source(root, root / models[model]["probability_dir"])
        for source in group["probability_source"].unique():
            if require_benchmark_source(root, Path(source)) != expected:
                raise ValueError(f"Wrong model probability source: {model}")
        local = group.set_index("municipality_key").sort_index()
        original = reference.sort_index()
        if not local.index.equals(original.index):
            raise ValueError(f"Municipal keys differ from original PAM reference: {model}")
        if not np.allclose(local["pam_planted_area_ha"].to_numpy(dtype=float),
                           original["pam_planted_area_ha"].to_numpy(dtype=float), equal_nan=True):
            raise ValueError(f"PAM reference values changed: {model}")
        if not np.array_equal(local["pam_value_status"].to_numpy(), original["pam_value_status"].to_numpy()):
            raise ValueError(f"PAM missing-value policy changed: {model}")


def probability_paths_by_model(root: Path) -> dict[str, dict[str, Path]]:
    result: dict[str, dict[str, Path]] = {}
    for model, info in threshold_audit_models(root).items():
        directory = Path(info["probability_dir"])
        if not directory.is_absolute():
            directory = root / directory
        paths = sorted(directory.glob("*.tif"))
        keyed = {tile_key(path): path for path in paths}
        if len(keyed) != len(paths):
            raise ValueError(f"Duplicate spatial tile keys for {model}")
        if len(keyed) != 169:
            raise ValueError(f"Expected 169 benchmark probability tiles for {model}, found {len(keyed)}")
        if any(require_benchmark_source(root, path).parent != directory.resolve() for path in paths):
            raise ValueError(f"Probability tiles must resolve inside the benchmark directory: {model}")
        result[model] = keyed
    common = set.intersection(*(set(paths) for paths in result.values()))
    if not common:
        raise ValueError("No common probability tiles across models.")
    for model, paths in result.items():
        if set(paths) != common:
            raise ValueError(f"Probability tile coverage differs for {model}.")
    return result


def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator != 0 else float("nan")


def inventory(out: Path) -> int:
    root = ROOT
    require_benchmark_source(root, out)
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


def compute_areas(out: Path, block_size=512, overwrite=False) -> int:
    root = ROOT
    require_benchmark_source(root, out)
    out.mkdir(parents=True, exist_ok=True)
    output_csv = out / "municipal_area_comparison.csv"
    if output_csv.exists() and not overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output_csv}")

    municipalities = load_municipal_reference(root)
    n_zones = len(municipalities)
    sources = probability_paths_by_model(root)
    scenarios = scenario_thresholds(root)
    tile_keys = sorted(next(iter(sources.values())).keys())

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
            for window in windows(reference.width, reference.height, block_size):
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


def paired_metrics(group: pd.DataFrame) -> dict[str, float | int]:
    paired = group[group["pam_value_status"].isin(["valid_positive", "valid_zero"])].copy()
    official = paired["pam_planted_area_ha"].to_numpy(dtype="float64")
    mapped = paired["mapped_area_ha"].to_numpy(dtype="float64")
    error = mapped - official
    absolute = np.abs(error)
    official_sum = float(official.sum())
    mapped_valid_sum = float(mapped.sum())
    missing_mapped = float(group.loc[group["pam_value_status"].eq("missing"), "mapped_area_ha"].sum())
    statewide = float(group["mapped_area_ha"].sum())
    if len(paired) >= 2 and np.std(official) > 0 and np.std(mapped) > 0:
        pearson = stats.pearsonr(official, mapped)
        spearman = stats.spearmanr(official, mapped)
        regression = stats.linregress(official, mapped)
        r_squared = 1.0 - float(np.square(error).sum() / np.square(official - official.mean()).sum())
    else:
        pearson = spearman = regression = None
        r_squared = np.nan
    bias = float(error.sum())
    return {
        "n_municipalities": int(len(paired)),
        "official_area_sum_ha": official_sum,
        "mapped_area_sum_valid_municipalities_ha": mapped_valid_sum,
        "mapped_area_sum_missing_municipalities_ha": missing_mapped,
        "mapped_area_sum_all_municipalities_ha": statewide,
        "mapped_area_missing_municipalities_percent_statewide": 100.0 * safe_div(missing_mapped, statewide),
        "bias_ha": bias,
        "absolute_bias_ha": abs(bias),
        "relative_bias_percent": 100.0 * safe_div(bias, official_sum),
        "MAE_ha": float(absolute.mean()),
        "median_absolute_error_ha": float(np.median(absolute)),
        "RMSE_ha": float(np.sqrt(np.square(error).mean())),
        "WAPE_percent": 100.0 * safe_div(float(absolute.sum()), official_sum),
        "Pearson_r": float(pearson.statistic) if pearson else np.nan,
        "Pearson_p_value": float(pearson.pvalue) if pearson else np.nan,
        "Spearman_rho": float(spearman.statistic) if spearman else np.nan,
        "Spearman_p_value": float(spearman.pvalue) if spearman else np.nan,
        "R_squared": r_squared,
        "regression_slope": float(regression.slope) if regression else np.nan,
        "regression_intercept": float(regression.intercept) if regression else np.nan,
    }


def build_gpkg(root: Path, out: Path, long_df: pd.DataFrame) -> None:
    municipalities = load_municipal_reference(root)
    fixed = long_df[long_df["scenario"].eq("A_fixed_0p50")].copy()
    layer = municipalities[
        ["municipality_code", "municipality_key", "municipality_name", "pam_planted_area_ha", "pam_value_status", "geometry"]
    ].copy()
    for model in MODEL_ORDER:
        slug = MODEL_SLUG[model]
        subset = fixed[fixed["model"].eq(model)].set_index("municipality_key")
        for source, suffix in [
            ("mapped_area_ha", "area_ha"),
            ("difference_ha", "diff_ha"),
            ("relative_error_percent", "relerr_pct"),
        ]:
            layer[f"{slug}_{suffix}"] = layer["municipality_key"].map(subset[source])
    gpkg = out / "municipal_area_analysis.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    layer.to_file(gpkg, layer="municipal_results_0p50", driver="GPKG")
    layer[layer["pam_value_status"].eq("missing")].to_file(gpkg, layer="municipal_pam_missing", driver="GPKG")
    long_geo = long_df.merge(
        municipalities[["municipality_key", "geometry"]], on="municipality_key", how="left"
    )
    gpd.GeoDataFrame(long_geo, geometry="geometry", crs=municipalities.crs).to_file(
        gpkg, layer="municipal_results_long", driver="GPKG"
    )


def compute_metrics(out: Path) -> int:
    root = ROOT
    source = out / "municipal_area_comparison.csv"
    require_benchmark_source(root, source)
    if not source.exists():
        raise FileNotFoundError(source)
    long_df = pd.read_csv(source, dtype={"municipality_code": "string", "municipality_key": "string", "pam_value_status": "string"}, keep_default_na=False, na_values=[""])
    validate_municipal_rows(root, long_df)
    metrics_rows = []
    for (model, scenario, threshold), group in long_df.groupby(["model", "scenario", "threshold"], sort=False):
        metrics_rows.append({"model": model, "scenario": scenario, "threshold": threshold, **paired_metrics(group)})
    metrics = pd.DataFrame(metrics_rows)
    model_rank = {model: index for index, model in enumerate(MODEL_ORDER)}
    metrics["_model_order"] = metrics["model"].map(model_rank)
    metrics = metrics.sort_values(["scenario", "WAPE_percent", "RMSE_ha", "MAE_ha", "absolute_bias_ha", "_model_order"])
    metrics["rank_within_scenario"] = metrics.groupby("scenario").cumcount() + 1
    metrics.drop(columns="_model_order").to_csv(out / "municipal_metrics_summary.csv", index=False)

    fixed = long_df[long_df["scenario"].eq("A_fixed_0p50")].copy()
    statewide_by_model = fixed.groupby("model")["mapped_area_ha"].sum()
    missing_rows = fixed[fixed["pam_value_status"].eq("missing")].copy()
    missing_rows["statewide_model_area_ha"] = missing_rows["model"].map(statewide_by_model)
    missing_rows["percent_of_statewide_model_area"] = 100.0 * missing_rows["mapped_area_ha"] / missing_rows["statewide_model_area_ha"]
    missing_rows["notes"] = "PAM municipal ausente; área mapeada não implica erro do modelo."
    missing_rows[
        [
            "model",
            "municipality_code",
            "municipality_name",
            "mapped_area_ha",
            "statewide_model_area_ha",
            "percent_of_statewide_model_area",
            "pam_value_status",
            "notes",
        ]
    ].sort_values(["model", "mapped_area_ha"], ascending=[True, False]).to_csv(
        out / "mapped_area_in_pam_missing_municipalities.csv", index=False
    )
    missing_summary = (
        missing_rows.groupby("model", as_index=False)
        .agg(
            n_missing_municipalities=("municipality_key", "nunique"),
            mapped_area_missing_municipalities_ha=("mapped_area_ha", "sum"),
            statewide_model_area_ha=("statewide_model_area_ha", "first"),
        )
    )
    missing_summary["percent_of_statewide_model_area"] = (
        100.0 * missing_summary["mapped_area_missing_municipalities_ha"] / missing_summary["statewide_model_area_ha"]
    )
    missing_summary.to_csv(out / "pam_missing_impact_summary.csv", index=False)

    top_records = []
    paired = fixed[fixed["pam_value_status"].isin(["valid_positive", "valid_zero"])].copy()
    for model in MODEL_ORDER:
        group = paired[paired["model"].eq(model)]
        selections = {
            "largest_overestimates_ha": group.nlargest(20, "difference_ha"),
            "largest_underestimates_ha": group.nsmallest(20, "difference_ha"),
            "largest_absolute_errors_ha": group.nlargest(20, "absolute_error_ha"),
        }
        for error_type, selected in selections.items():
            for rank, (_, row) in enumerate(selected.iterrows(), start=1):
                top_records.append({"model": model, "error_type": error_type, "rank": rank, **row.to_dict()})
        for rank, (_, row) in enumerate(
            missing_rows[missing_rows["model"].eq(model)].nlargest(20, "mapped_area_ha").iterrows(), start=1
        ):
            top_records.append({"model": model, "error_type": "largest_mapped_area_with_missing_pam", "rank": rank, **row.to_dict()})
    pd.DataFrame(top_records).to_csv(out / "municipal_top_errors_0p50.csv", index=False)

    fixed_metrics = metrics[metrics["scenario"].eq("A_fixed_0p50")].copy()
    article = fixed_metrics[
        [
            "rank_within_scenario",
            "model",
            "n_municipalities",
            "official_area_sum_ha",
            "mapped_area_sum_valid_municipalities_ha",
            "relative_bias_percent",
            "MAE_ha",
            "RMSE_ha",
            "WAPE_percent",
            "Pearson_r",
            "Spearman_rho",
        ]
    ].rename(
        columns={
            "rank_within_scenario": "Posição",
            "model": "Modelo",
            "n_municipalities": "Municípios avaliados",
            "official_area_sum_ha": "Área PAM acumulada (ha)",
            "mapped_area_sum_valid_municipalities_ha": "Área mapeada acumulada (ha)",
            "relative_bias_percent": "Viés (%)",
            "MAE_ha": "MAE (ha)",
            "RMSE_ha": "RMSE (ha)",
            "WAPE_percent": "WAPE (%)",
            "Pearson_r": "Pearson r",
            "Spearman_rho": "Spearman rho",
        }
    )
    article.to_csv(out / "table_municipal_model_comparison_0p50.csv", index=False)
    (out / "table_municipal_model_comparison_0p50.md").write_text(
        "# Comparação municipal dos modelos no limiar 0,50\n\n" + markdown_table(article), encoding="utf-8"
    )
    build_gpkg(root, out, long_df)
    print(fixed_metrics[["rank_within_scenario", "model", "WAPE_percent", "RMSE_ha", "MAE_ha", "relative_bias_percent"]].to_string(index=False))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["inventory", "area", "metrics", "all"], default="all")
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    out = output_dir(ROOT)
    if args.stage in ("all", "inventory"):
        inventory(out)
    if args.stage in ("all", "area"):
        compute_areas(out, args.block_size, args.overwrite)
    if args.stage in ("all", "metrics"):
        compute_metrics(out)


if __name__ == "__main__":
    main()
