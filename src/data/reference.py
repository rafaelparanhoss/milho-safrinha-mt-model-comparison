"""Select external points, measure original polygon proximity and apply the 500 m rule."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.files import ROOT, CHECKS, sha256_file, load_yaml

DATA_DIR = ROOT / "data/processed"
AUDIT_DIR = CHECKS / "reference"
LOGS_DIR = ROOT / "outputs/logs"
INPUT_SHP = ROOT / "data/vector/sample_points_2nd_crop_corn_2023.shp"
MT_BOUNDARY = ROOT / "data/vector/limits/mt_boundary.gpkg"
EXTERNAL_LAYER = "external_validation_mt_2023_candidate"
METRIC_CRS = "EPSG:5880"

ORIGINAL_GPKG = ROOT / "data" / "processed" / "samples_final_split.gpkg"
ORIGINAL_LAYER = "samples_final_split"
EXTERNAL_GPKG = DATA_DIR / "external_validation_mt_2023_candidate.gpkg"
POLYGON_PROXIMITY_CSV = AUDIT_DIR / "original_polygon_external_proximity.csv"
EXTERNAL_AUDIT_CSV = AUDIT_DIR / "external_point_overlap_audit.csv"

OUTPUT_GPKG = DATA_DIR / "samples_split_500m.gpkg"
OUTPUT_LAYER = "samples_split_500m"
EXCLUDED_GPKG = DATA_DIR / "reference_polygons_excluded_500m.gpkg"
EXCLUDED_LAYER = "excluded_reference_polygons_500m"
EXCLUSIONS_CSV = AUDIT_DIR / "reference_500m_exclusions.csv"

LOG_PATH = LOGS_DIR / "reference.log"

THRESHOLD_M = 500
EXPECTED_ORIGINAL = 2205
EXPECTED_EXCLUDED = 17
EXPECTED_RETAINED = 2188
EXPECTED_EXTERNAL = 551
EPSG = 4674


def snapshot(paths: list[Path]) -> dict[str, tuple[int, int, str]]:
    return {
        str(path.resolve()): (path.stat().st_size, path.stat().st_mtime_ns, sha256_file(path))
        for path in paths
    }


def spatial_subset(points: gpd.GeoDataFrame, boundary: gpd.GeoDataFrame) -> pd.Series:
    boundary_for_points = boundary.to_crs(points.crs)
    union = boundary_for_points.geometry.union_all()
    return points.geometry.within(union) | points.geometry.touches(union)


def subset_points():
    points = gpd.read_file(INPUT_SHP)
    boundary = gpd.read_file(MT_BOUNDARY)
    candidate = points.loc[spatial_subset(points, boundary)].copy()
    if (len(candidate) != 551 or not candidate['2nd_crop'].eq('corn').all()
            or not candidate['year'].astype(int).eq(2023).all() or not candidate.id.is_unique):
        raise ValueError("Unexpected external sample; check source, fields and boundary")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if EXTERNAL_GPKG.exists():
        raise FileExistsError(EXTERNAL_GPKG)
    candidate.to_file(EXTERNAL_GPKG, layer=EXTERNAL_LAYER, driver="GPKG")


def proximity_bin(distance: float) -> str:
    if not np.isfinite(distance):
        return "not available"
    if distance <= 1e-9:
        return "0 m / intersects"
    if distance <= 30:
        return ">0-30 m"
    if distance <= 60:
        return ">30-60 m"
    if distance <= 90:
        return ">60-90 m"
    if distance <= 150:
        return ">90-150 m"
    if distance <= 300:
        return ">150-300 m"
    return ">300 m"


BIN_ORDER = [
    "0 m / intersects",
    ">0-30 m",
    ">30-60 m",
    ">60-90 m",
    ">90-150 m",
    ">150-300 m",
    ">300 m",
]


def ordered_bin_counts(values: pd.Series) -> pd.Series:
    return values.value_counts().reindex(BIN_ORDER, fill_value=0).astype(int)


def join_values(values: pd.Series) -> str:
    unique = sorted({str(value) for value in values.dropna()})
    return ";".join(unique)


def validate_inputs(external: gpd.GeoDataFrame, polygons: gpd.GeoDataFrame) -> None:
    if len(external) != 551:
        raise ValueError(f"Expected 551 Selection external points, found {len(external)}")
    if len(polygons) != 2205:
        raise ValueError(f"Expected 2,205 original polygons, found {len(polygons)}")
    if set(external.geom_type.dropna()) != {"Point"}:
        raise ValueError(f"External geometry types must be Point: {external.geom_type.value_counts().to_dict()}")
    if not set(polygons.geom_type.dropna()).issubset({"Polygon", "MultiPolygon"}):
        raise ValueError(f"Unexpected original polygon geometries: {polygons.geom_type.value_counts().to_dict()}")
    if str(external.crs) != "EPSG:4674" or str(polygons.crs) != "EPSG:4674":
        raise ValueError(f"Both stored source datasets must be EPSG:4674: {external.crs}, {polygons.crs}")
    for field in ("class", "subclass", "split"):
        if field not in polygons.columns:
            raise ValueError(f"Original reference polygons lack required field: {field}")
    if "2nd_crop" not in external.columns or set(external["2nd_crop"].dropna()) != {"corn"}:
        raise ValueError("Selection external points must retain their maize-only corn field.")
    if "year" not in external.columns or set(external["year"].dropna().astype(str)) != {"2023"}:
        raise ValueError("Selection external points must retain year 2023.")


def exact_intersections(
    external: gpd.GeoDataFrame, polygons: gpd.GeoDataFrame
) -> pd.DataFrame:
    left = external[["external_point_index", "geometry"]]
    right = polygons[["original_polygon_index", "class", "subclass", "split", "geometry"]]
    joined = gpd.sjoin(left, right, how="left", predicate="intersects")
    return joined.loc[joined["original_polygon_index"].notna()].copy()


def nearest_records(
    external: gpd.GeoDataFrame, polygons: gpd.GeoDataFrame
) -> pd.DataFrame:
    external_m = external.to_crs(METRIC_CRS)[["external_point_index", "geometry"]]
    polygons_m = polygons.to_crs(METRIC_CRS)[
        ["original_polygon_index", "class", "subclass", "split", "geometry"]
    ]
    nearest = gpd.sjoin_nearest(
        external_m,
        polygons_m,
        how="left",
        distance_col="nearest_distance_m",
    )
    nearest = nearest.sort_values(
        ["external_point_index", "nearest_distance_m", "original_polygon_index"]
    ).drop_duplicates("external_point_index", keep="first")
    return nearest.drop(columns=["geometry", "index_right"], errors="ignore")


def polygon_nearest_records(
    polygons: gpd.GeoDataFrame, external: gpd.GeoDataFrame
) -> pd.DataFrame:
    polygons_m = polygons.to_crs(METRIC_CRS)[["original_polygon_index", "geometry"]]
    external_m = external.to_crs(METRIC_CRS)[["external_point_index", "geometry"]]
    nearest = gpd.sjoin_nearest(
        polygons_m,
        external_m,
        how="left",
        distance_col="nearest_external_distance_m",
    )
    nearest = nearest.sort_values(
        ["original_polygon_index", "nearest_external_distance_m", "external_point_index"]
    ).drop_duplicates("original_polygon_index", keep="first")
    return nearest.drop(columns=["geometry", "index_right"], errors="ignore")


def measure_proximity() -> int:
    for directory in (AUDIT_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    if not EXTERNAL_GPKG.exists() or not ORIGINAL_GPKG.exists():
        raise FileNotFoundError("Proximity requires the Selection external GeoPackage and original polygon GeoPackage.")
    input_hashes = snapshot([EXTERNAL_GPKG, ORIGINAL_GPKG])
    external = gpd.read_file(EXTERNAL_GPKG, layer=EXTERNAL_LAYER)
    polygons = gpd.read_file(ORIGINAL_GPKG)
    validate_inputs(external, polygons)
    external = external.copy()
    polygons = polygons.copy()
    external["external_point_index"] = external.index.astype(int)
    polygons["original_polygon_index"] = polygons.index.astype(int)

    intersections = exact_intersections(external, polygons)
    nearest = nearest_records(external, polygons)
    external_audit = external.merge(nearest, on="external_point_index", how="left", suffixes=("", "_nearest"))
    if external_audit.geometry.name != "geometry":
        external_audit = gpd.GeoDataFrame(external_audit, geometry="geometry", crs=external.crs)
    intersection_summary = (
        intersections.groupby("external_point_index")
        .agg(
            intersected_polygon_count=("original_polygon_index", "size"),
            intersected_polygon_indices=("original_polygon_index", join_values),
            intersected_polygon_classes=("class", join_values),
            intersected_polygon_subclasses=("subclass", join_values),
            intersected_polygon_splits=("split", join_values),
        )
        .reset_index()
    )
    external_audit = external_audit.merge(intersection_summary, on="external_point_index", how="left")
    external_audit["intersected_polygon_count"] = external_audit["intersected_polygon_count"].fillna(0).astype(int)
    for field in [
        "intersected_polygon_indices",
        "intersected_polygon_classes",
        "intersected_polygon_subclasses",
        "intersected_polygon_splits",
    ]:
        external_audit[field] = external_audit[field].fillna("")
    external_audit["flag_external_intersection"] = external_audit["intersected_polygon_count"].gt(0)
    external_audit["flag_maize_nonmaize_intersection"] = external_audit[
        "intersected_polygon_classes"
    ].str.split(";").apply(lambda values: "0" in values if values else False)
    external_audit.loc[external_audit["flag_external_intersection"], "nearest_distance_m"] = 0.0
    external_audit["nearest_proximity_bin"] = external_audit["nearest_distance_m"].apply(proximity_bin)

    polygon_nearest = polygon_nearest_records(polygons, external)
    polygon_audit = polygons.merge(polygon_nearest, on="original_polygon_index", how="left", suffixes=("", "_nearest"))
    if polygon_audit.geometry.name != "geometry":
        polygon_audit = gpd.GeoDataFrame(polygon_audit, geometry="geometry", crs=polygons.crs)
    polygon_intersections = (
        intersections.groupby("original_polygon_index")
        .agg(
            external_intersection_count=("external_point_index", "nunique"),
            intersecting_external_point_indices=("external_point_index", join_values),
        )
        .reset_index()
    )
    polygon_audit = polygon_audit.merge(polygon_intersections, on="original_polygon_index", how="left")
    polygon_audit["external_intersection_count"] = polygon_audit[
        "external_intersection_count"
    ].fillna(0).astype(int)
    polygon_audit["intersecting_external_point_indices"] = polygon_audit[
        "intersecting_external_point_indices"
    ].fillna("")
    polygon_audit["flag_external_intersection"] = polygon_audit[
        "external_intersection_count"
    ].gt(0)
    polygon_audit.loc[polygon_audit["flag_external_intersection"], "nearest_external_distance_m"] = 0.0
    polygon_audit["external_proximity_bin"] = polygon_audit[
        "nearest_external_distance_m"
    ].apply(proximity_bin)

    external_bin_counts = ordered_bin_counts(external_audit["nearest_proximity_bin"])
    polygon_bin_counts = ordered_bin_counts(polygon_audit["external_proximity_bin"])
    external_csv = external_audit.drop(columns="geometry")
    polygon_csv = polygon_audit.drop(columns="geometry")
    external_csv.to_csv(AUDIT_DIR / "external_point_overlap_audit.csv", index=False, encoding="utf-8")
    polygon_csv.to_csv(
        AUDIT_DIR / "original_polygon_external_proximity.csv", index=False, encoding="utf-8"
    )
    after_hashes = snapshot([EXTERNAL_GPKG, ORIGINAL_GPKG])
    if after_hashes != input_hashes:
        raise RuntimeError("A Proximity source input changed during this read-only audit.")
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "external_points": len(external),
        "original_polygons": len(polygons),
        "intersecting_external_points": int(external_audit["flag_external_intersection"].sum()),
        "unique_intersected_polygons": int(intersections["original_polygon_index"].nunique()),
        "external_distance_bins": external_bin_counts.to_dict(),
        "polygon_distance_bins": polygon_bin_counts.to_dict(),
        "source_inputs_preserved": True,
    }
    (LOGS_DIR / "proximity.log").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    return 0


def counts(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    return {
        "class": {str(key): int(value) for key, value in frame["class"].value_counts().sort_index().items()},
        "split": {str(key): int(value) for key, value in frame["split"].value_counts().sort_index().items()},
        "class_by_split": {
            f"class_{class_value}_{split}": int(value)
            for (class_value, split), value in frame.groupby(["class", "split"]).size().sort_index().items()
        },
    }


def geometry_fingerprints(frame: gpd.GeoDataFrame) -> pd.Series:
    return frame.geometry.to_wkb(hex=True)


def validate_source(original: gpd.GeoDataFrame, external: gpd.GeoDataFrame) -> None:
    if len(original) != EXPECTED_ORIGINAL:
        raise ValueError(f"Original reference count is {len(original)}, expected {EXPECTED_ORIGINAL}.")
    if len(external) != EXPECTED_EXTERNAL:
        raise ValueError(f"External reference count is {len(external)}, expected {EXPECTED_EXTERNAL}.")
    if original.crs.to_epsg() != EPSG or external.crs.to_epsg() != EPSG:
        raise ValueError("Both source layers must retain EPSG:4674.")
    required = {"class", "subclass", "split", "geometry"}
    missing = required.difference(original.columns)
    if missing:
        raise ValueError(f"Original layer lacks required fields: {sorted(missing)}")
    if not original.geometry.is_valid.all() or original.geometry.is_empty.any() or original.geometry.isna().any():
        raise ValueError("Original layer has invalid, empty, or null geometries.")
    if set(original["class"].dropna()) != {0, 1}:
        raise ValueError("Unexpected original class values.")
    if set(original["split"].dropna()) != {"train", "val", "test"}:
        raise ValueError("Unexpected original split values.")


def load_exclusion_table() -> pd.DataFrame:
    polygon_audit = pd.read_csv(POLYGON_PROXIMITY_CSV)
    external_audit = pd.read_csv(EXTERNAL_AUDIT_CSV)
    required_polygon = {"original_polygon_index", "external_point_index", "nearest_external_distance_m", "class", "subclass", "split"}
    required_external = {"external_point_index", "id"}
    if missing := required_polygon.difference(polygon_audit.columns):
        raise ValueError(f"Polygon proximity table lacks fields: {sorted(missing)}")
    if missing := required_external.difference(external_audit.columns):
        raise ValueError(f"External audit table lacks fields: {sorted(missing)}")
    if len(polygon_audit) != EXPECTED_ORIGINAL or len(external_audit) != EXPECTED_EXTERNAL:
        raise ValueError("Proximity audit tables do not match expected input record counts.")
    if polygon_audit["original_polygon_index"].duplicated().any():
        raise ValueError("Polygon proximity audit has duplicate original polygon indices.")
    if external_audit["external_point_index"].duplicated().any():
        raise ValueError("External audit has duplicate external point indices.")

    excluded = polygon_audit.loc[
        pd.to_numeric(polygon_audit["nearest_external_distance_m"], errors="coerce").le(THRESHOLD_M)
    ].copy()
    if len(excluded) != EXPECTED_EXCLUDED:
        raise RuntimeError(
            f"500 m exclusion count is {len(excluded)}, expected {EXPECTED_EXCLUDED}. No output was created."
        )
    external_ids = external_audit[["external_point_index", "id"]].rename(columns={"id": "nearest_external_point_id"})
    # Multiple original polygons can share the same nearest external point.
    excluded = excluded.merge(external_ids, on="external_point_index", how="left", validate="many_to_one")
    if excluded["nearest_external_point_id"].isna().any():
        raise ValueError("Could not associate an external point ID with every excluded polygon.")
    return excluded.sort_values("original_polygon_index").reset_index(drop=True)


def filter_polygons() -> int:
    for directory in (AUDIT_DIR, DATA_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    required_inputs = [ORIGINAL_GPKG, EXTERNAL_GPKG, POLYGON_PROXIMITY_CSV, EXTERNAL_AUDIT_CSV]
    if missing := [path for path in required_inputs if not path.exists()]:
        raise FileNotFoundError(f"Required Proximity/source inputs are missing: {missing}")
    input_hashes = snapshot(required_inputs)
    original = gpd.read_file(ORIGINAL_GPKG, layer=ORIGINAL_LAYER)
    external = gpd.read_file(EXTERNAL_GPKG)
    validate_source(original, external)
    exclusion_table = load_exclusion_table()
    excluded_indices = exclusion_table["original_polygon_index"].astype(int).tolist()
    if min(excluded_indices) < 0 or max(excluded_indices) >= len(original):
        raise ValueError("Proximity polygon indices fall outside the original reference layer.")
    excluded = original.iloc[excluded_indices].copy()
    retained = original.drop(original.index[excluded_indices]).copy()
    if len(retained) != EXPECTED_RETAINED or len(excluded) != EXPECTED_EXCLUDED:
        raise RuntimeError("Constructed record counts fail the approved 500 m rule validation.")
    if not excluded[["class", "subclass", "split"]].reset_index(drop=True).equals(
        exclusion_table[["class", "subclass", "split"]].reset_index(drop=True)
    ):
        raise RuntimeError("Source attributes do not agree with the Proximity exclusion audit. No output was created.")
    retained_distances = pd.read_csv(POLYGON_PROXIMITY_CSV).set_index("original_polygon_index").loc[
        retained.index, "nearest_external_distance_m"
    ]
    if pd.to_numeric(retained_distances, errors="coerce").le(THRESHOLD_M).any():
        raise RuntimeError("A retained polygon is <=500 m from an external point. No output was created.")
    if geometry_fingerprints(retained).duplicated().any() or geometry_fingerprints(excluded).duplicated().any():
        raise RuntimeError("Duplicate geometries detected in output subsets. No output was created.")
    if not retained.geometry.is_valid.all() or not excluded.geometry.is_valid.all():
        raise RuntimeError("Invalid geometries detected in output subsets. No output was created.")

    retained = retained.copy()
    retained["separation_rule_m"] = THRESHOLD_M
    excluded = excluded.copy()
    excluded["original_polygon_index"] = excluded.index.astype(int)
    excluded["minimum_distance_m"] = exclusion_table["nearest_external_distance_m"].to_numpy()
    excluded["nearest_external_point_id"] = exclusion_table["nearest_external_point_id"].to_numpy()
    excluded["exclusion_reason"] = "distance_to_external_validation_le_500m"

    # Every precondition is checked before any new GeoPackage is written.
    retained.to_file(OUTPUT_GPKG, layer=OUTPUT_LAYER, driver="GPKG", index=False)
    excluded.to_file(EXCLUDED_GPKG, layer=EXCLUDED_LAYER, driver="GPKG", index=False)
    exclusion_csv = excluded.drop(columns="geometry").copy()
    exclusion_csv.to_csv(EXCLUSIONS_CSV, index=False, encoding="utf-8")

    written_retained = gpd.read_file(OUTPUT_GPKG, layer=OUTPUT_LAYER)
    written_excluded = gpd.read_file(EXCLUDED_GPKG, layer=EXCLUDED_LAYER)
    if len(written_retained) != EXPECTED_RETAINED or len(written_excluded) != EXPECTED_EXCLUDED:
        raise RuntimeError("Written GeoPackage counts do not match the validated subsets.")
    if written_retained.crs.to_epsg() != EPSG or written_excluded.crs.to_epsg() != EPSG:
        raise RuntimeError("Written GeoPackage CRS is not EPSG:4674.")
    if not written_retained.geometry.is_valid.all() or not written_excluded.geometry.is_valid.all():
        raise RuntimeError("Written GeoPackage contains invalid geometries.")
    if snapshot(required_inputs) != input_hashes:
        raise RuntimeError("An immutable source input changed during the run.")
    log = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "threshold_m": THRESHOLD_M,
        "original_polygons": len(original),
        "excluded_polygons": len(excluded),
        "retained_polygons": len(retained),
        "excluded_counts": counts(excluded),
        "retained_counts": counts(retained),
        "source_inputs_preserved": True,
        "outputs": [str(OUTPUT_GPKG), str(EXCLUDED_GPKG), str(EXCLUSIONS_CSV)],
    }
    LOG_PATH.write_text(json.dumps(log, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps(log, indent=2, ensure_ascii=True))
    return 0


def split_samples(args) -> int:
    root = ROOT
    config = load_yaml(root / args.config)
    source = root / config["samples_original_gpkg"]
    output = root / config["samples_split_gpkg"]
    samples = gpd.read_file(source, layer=config["samples_original_layer"])
    class_field = config["class_field"]
    seed = int(config["split"]["seed"])

    train, remainder = train_test_split(
        samples,
        train_size=float(config["split"]["train_fraction"]),
        random_state=seed,
        stratify=samples[class_field],
    )
    relative_test = float(config["split"]["test_fraction"]) / (
        float(config["split"]["test_fraction"]) + float(config["split"]["val_fraction"])
    )
    test, val = train_test_split(
        remainder,
        train_size=relative_test,
        random_state=seed,
        stratify=remainder[class_field],
    )
    parts = []
    for split, frame in (("train", train), ("test", test), ("val", val)):
        frame = frame.copy()
        frame[config["split_field"]] = split
        parts.append(frame)
    result = gpd.GeoDataFrame(pd.concat(parts).sort_index(), geometry="geometry", crs=samples.crs)
    summary = {
        "strategy": "sample-level stratified random split",
        "seed": seed,
        "total": len(result),
        "by_split": result.groupby(config["split_field"]).size().to_dict(),
        "by_split_class": {
            f"{split}:{int(label)}": int(count)
            for (split, label), count in result.groupby([config["split_field"], class_field]).size().items()
        },
        "output": str(output),
    }
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        return 0
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite to replace only this processed copy: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    result.to_file(output, layer=config["samples_split_layer"], driver="GPKG")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "split", "points", "proximity", "filter"], default="all")
    parser.add_argument("--config", default="configs/split.yaml", help="Polygon split configuration")
    parser.add_argument("--dry-run", action="store_true", help="Preview the split only")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing the original split")
    args = parser.parse_args()
    if args.stage in ("all", "split"):
        status = split_samples(args)
        if status or args.dry_run:
            return status
    if args.stage in ("all", "points"):
        subset_points()
    if args.stage in ("all", "proximity"):
        status = measure_proximity()
        if status:
            return status
    if args.stage in ("all", "filter"):
        return filter_polygons()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
