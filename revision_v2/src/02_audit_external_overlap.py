from __future__ import annotations

"""Stage 2 spatial-overlap and proximity audit for Revision V2.

The script reads only the Stage 1 external candidate points and the original
reference polygons. It never excludes features, rebuilds splits, or trains models.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REVISION_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REVISION_DIR.parent
EXTERNAL_PATH = (
    REVISION_DIR / "data_processed" / "external_validation_mt_2023_candidate.gpkg"
)
EXTERNAL_LAYER = "external_validation_mt_2023_candidate"
ORIGINAL_PATH = (
    PROJECT_ROOT / "data" / "v3" / "processed" / "unet2d_final" / "samples_final_split.gpkg"
)
AUDIT_DIR = REVISION_DIR / "audit"
PROCESSED_DIR = REVISION_DIR / "data_processed"
FIGURES_DIR = REVISION_DIR / "figures"
LOGS_DIR = REVISION_DIR / "logs"
OUTPUT_GPKG = PROCESSED_DIR / "external_validation_overlap_audit.gpkg"
EXTERNAL_LAYER_OUT = "external_points_audit"
POLYGON_LAYER_OUT = "original_polygons_audit"
METRIC_CRS = "EPSG:5880"


def relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot(paths: list[Path]) -> dict[str, tuple[int, int, str]]:
    return {
        str(path.resolve()): (path.stat().st_size, path.stat().st_mtime_ns, sha256(path))
        for path in paths
    }


def markdown_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        values = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return lines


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
        raise ValueError(f"Expected 551 Stage 1 external points, found {len(external)}")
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
        raise ValueError("Stage 1 external points must retain their maize-only corn field.")
    if "year" not in external.columns or set(external["year"].dropna().astype(str)) != {"2023"}:
        raise ValueError("Stage 1 external points must retain year 2023.")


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


def plot_overview(
    polygons: gpd.GeoDataFrame, external_audit: gpd.GeoDataFrame, path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(8, 8), facecolor="white")
    polygons.plot(ax=ax, facecolor="none", edgecolor="#bdbdbd", linewidth=0.28)
    non_intersecting = external_audit.loc[~external_audit["flag_external_intersection"]]
    intersecting = external_audit.loc[external_audit["flag_external_intersection"]]
    non_intersecting.plot(
        ax=ax,
        color="#d9a421",
        markersize=12,
        alpha=0.72,
        label="External point: no direct overlap",
    )
    intersecting.plot(
        ax=ax,
        color="#c64032",
        markersize=18,
        alpha=0.9,
        label="External point: intersects polygon",
    )
    ax.set_title("External points and original reference polygons", fontsize=11)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(color="#e0e0e0", linewidth=0.4)
    ax.legend(loc="lower left", fontsize=8, frameon=True, edgecolor="#888888")
    fig.tight_layout()
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def write_report(
    path: Path,
    external: gpd.GeoDataFrame,
    polygons: gpd.GeoDataFrame,
    intersections: pd.DataFrame,
    external_audit: gpd.GeoDataFrame,
    polygon_audit: gpd.GeoDataFrame,
    external_bin_counts: pd.Series,
    polygon_bin_counts: pd.Series,
    input_hashes: dict[str, tuple[int, int, str]],
) -> None:
    intersecting_points = external_audit.loc[external_audit["flag_external_intersection"]]
    unique_polygons = int(intersections["original_polygon_index"].nunique())
    class_pairs = intersections["class"].value_counts().sort_index()
    split_pairs = intersections["split"].value_counts().sort_index()
    class_split_pairs = intersections.groupby(["class", "split"]).size().sort_index()
    multiple_points = int((external_audit["intersected_polygon_count"] > 1).sum())
    conflict_pairs = intersections.loc[intersections["class"].eq(0)]
    conflict_points = int(conflict_pairs["external_point_index"].nunique())
    distances = external_audit["nearest_distance_m"].astype(float)
    summary = {
        "min": float(distances.min()),
        "p25": float(distances.quantile(0.25)),
        "median": float(distances.median()),
        "mean": float(distances.mean()),
        "p75": float(distances.quantile(0.75)),
        "p90": float(distances.quantile(0.90)),
        "p95": float(distances.quantile(0.95)),
        "max": float(distances.max()),
    }
    percentage = 100 * len(intersecting_points) / len(external)
    lines = [
        "# External vs Original Reference Spatial Audit",
        "",
        "## 1. Inputs",
        "",
        f"- External input: `{relative(EXTERNAL_PATH)}`, layer `{EXTERNAL_LAYER}`; `{len(external)}` Point features in `{external.crs}`.",
        f"- Original input: `{relative(ORIGINAL_PATH)}`; `{len(polygons)}` Polygon features in `{polygons.crs}`.",
        f"- External crop field `2nd_crop`: `{external['2nd_crop'].value_counts().to_dict()}`; year: `{external['year'].value_counts().to_dict()}`.",
        f"- Original class values: `{polygons['class'].value_counts().sort_index().to_dict()}`; split values: `{polygons['split'].value_counts().to_dict()}`.",
        f"- Input SHA-256 values: external GeoPackage `{input_hashes[str(EXTERNAL_PATH.resolve())][2]}`; original GeoPackage `{input_hashes[str(ORIGINAL_PATH.resolve())][2]}`.",
        "- Stored source CRS was not changed. Nearest distances were calculated in `EPSG:5880` (SIRGAS 2000 / Brazil Polyconic), in metres.",
        "",
        "## 2. Exact intersections",
        "",
        f"- External points intersecting one or more original polygons: `{len(intersecting_points)}` of `{len(external)}` (`{percentage:.2f}%`).",
        f"- Unique original polygons intersected: `{unique_polygons}` of `{len(polygons)}`.",
        f"- Total point-polygon intersection pairs: `{len(intersections)}`.",
        f"- External points with multiple-polygon intersections: `{multiple_points}`.",
        "- Direct overlap means an external point lies within or touches an original polygon.",
        "",
        "## 3. Intersections by class and split",
        "",
    ]
    lines.extend(markdown_table(["Original class", "Intersection pairs"], [[key, value] for key, value in class_pairs.items()]))
    lines.extend(["", "### By split", ""])
    lines.extend(markdown_table(["Split", "Intersection pairs"], [[key, value] for key, value in split_pairs.items()]))
    lines.extend(["", "### By class and split", ""])
    lines.extend(
        markdown_table(
            ["Original class", "Split", "Intersection pairs"],
            [[class_value, split_value, count] for (class_value, split_value), count in class_split_pairs.items()],
        )
    )
    lines.extend(
        [
            "",
            "## 4. Label conflicts",
            "",
            f"- External points represent maize (`corn`). Intersections with original maize polygons (`class = 1`): `{int((intersections['class'] == 1).sum())}` pair(s).",
            f"- Intersections with original non-maize polygons (`class = 0`): `{len(conflict_pairs)}` pair(s), involving `{conflict_points}` external point(s).",
            "- Maize-versus-non-maize direct intersections are retained as audit flags for later human inspection; no feature was removed or relabeled.",
            "",
            "## 5. Nearest-distance distribution",
            "",
        ]
    )
    lines.extend(markdown_table(["Statistic", "Distance (m)"], [[key, f"{value:.3f}"] for key, value in summary.items()]))
    lines.extend(
        [
            "",
            "## 6. Proximity bins",
            "",
        ]
    )
    lines.extend(markdown_table(["External point nearest-distance bin", "Count"], [[bin_name, count] for bin_name, count in external_bin_counts.items()]))
    lines.extend(
        [
            "",
            "- These bins are descriptive only. They are not an exclusion rule or independence decision.",
            "",
            "## 7. Original polygons potentially affected",
            "",
            "- Polygon-level audit contains every original polygon, its original class/subclass/split values, intersection count, nearest external point, metric distance, and descriptive proximity bin.",
        ]
    )
    lines.extend(markdown_table(["Original polygon nearest-distance bin", "Count"], [[bin_name, count] for bin_name, count in polygon_bin_counts.items()]))
    lines.extend(
        [
            "",
            "## 8. Interpretation",
            "",
            "- Direct overlap: an external point lies inside or touches an original reference polygon.",
            "- Spatial proximity: an external point is outside an original polygon but geographically close to it in the EPSG:5880 metric calculation.",
            "- Independence decision: not yet defined. Neither direct overlap nor any proximity bin is automatically treated as a removal rule at this stage.",
            "- The findings describe potential spatial dependence only; proximity itself is not called data leakage.",
            "",
            "## 9. Recommendation for next step",
            "",
            "Review the empirical overlap and distance results, then define an objective exclusion rule for original polygons before constructing the V2 train/test/validation reference set. Do not apply exclusions in this audit.",
            "",
            "## Outputs",
            "",
            f"- `{relative(AUDIT_DIR / 'external_point_overlap_audit.csv')}`",
            f"- `{relative(AUDIT_DIR / 'original_polygon_external_proximity.csv')}`",
            f"- `{relative(OUTPUT_GPKG)}` with layers `{EXTERNAL_LAYER_OUT}` and `{POLYGON_LAYER_OUT}`",
            f"- `{relative(FIGURES_DIR / 'external_vs_original_overlap_overview.png')}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    for directory in (AUDIT_DIR, PROCESSED_DIR, FIGURES_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    if not EXTERNAL_PATH.exists() or not ORIGINAL_PATH.exists():
        raise FileNotFoundError("Stage 2 requires the Stage 1 external GeoPackage and original polygon GeoPackage.")
    input_hashes = snapshot([EXTERNAL_PATH, ORIGINAL_PATH])
    external = gpd.read_file(EXTERNAL_PATH, layer=EXTERNAL_LAYER)
    polygons = gpd.read_file(ORIGINAL_PATH)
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
    if OUTPUT_GPKG.exists():
        OUTPUT_GPKG.unlink()
    external_audit.to_file(OUTPUT_GPKG, layer=EXTERNAL_LAYER_OUT, driver="GPKG")
    polygon_audit.to_file(OUTPUT_GPKG, layer=POLYGON_LAYER_OUT, driver="GPKG")
    plot_overview(polygons, external_audit, FIGURES_DIR / "external_vs_original_overlap_overview.png")
    write_report(
        AUDIT_DIR / "external_vs_original_overlap.md",
        external,
        polygons,
        intersections,
        external_audit,
        polygon_audit,
        external_bin_counts,
        polygon_bin_counts,
        input_hashes,
    )

    after_hashes = snapshot([EXTERNAL_PATH, ORIGINAL_PATH])
    if after_hashes != input_hashes:
        raise RuntimeError("A Stage 2 source input changed during this read-only audit.")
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
    (LOGS_DIR / "02_audit_external_overlap.log").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
