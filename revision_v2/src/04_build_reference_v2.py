from __future__ import annotations

"""Build the Revision V2 reference dataset using the approved 500 m rule.

The spatial distances are read from the Stage 2 polygon proximity audit; this
script does not recompute them. The original reference and external-validation
GeoPackages are treated as immutable inputs.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd


REVISION_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REVISION_DIR.parent
AUDIT_DIR = REVISION_DIR / "audit"
DATA_DIR = REVISION_DIR / "data_processed"
LOGS_DIR = REVISION_DIR / "logs"

ORIGINAL_GPKG = PROJECT_ROOT / "data" / "v3" / "processed" / "unet2d_final" / "samples_final_split.gpkg"
ORIGINAL_LAYER = "samples_final_split"
EXTERNAL_GPKG = DATA_DIR / "external_validation_mt_2023_candidate.gpkg"
POLYGON_PROXIMITY_CSV = AUDIT_DIR / "original_polygon_external_proximity.csv"
EXTERNAL_AUDIT_CSV = AUDIT_DIR / "external_point_overlap_audit.csv"

OUTPUT_GPKG = DATA_DIR / "samples_final_split_revision_v2_500m.gpkg"
OUTPUT_LAYER = "samples_final_split_revision_v2_500m"
EXCLUDED_GPKG = DATA_DIR / "reference_polygons_excluded_500m.gpkg"
EXCLUDED_LAYER = "excluded_reference_polygons_500m"
EXCLUSIONS_CSV = AUDIT_DIR / "reference_v2_500m_exclusions.csv"
REPORT_MD = AUDIT_DIR / "reference_v2_500m_build_report.md"
LOG_PATH = LOGS_DIR / "04_build_reference_v2.log"

THRESHOLD_M = 500
EXPECTED_ORIGINAL = 2205
EXPECTED_EXCLUDED = 17
EXPECTED_RETAINED = 2188
EXPECTED_EXTERNAL = 551
EPSG = 4674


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


def counts(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    return {
        "class": {str(key): int(value) for key, value in frame["class"].value_counts().sort_index().items()},
        "split": {str(key): int(value) for key, value in frame["split"].value_counts().sort_index().items()},
        "class_by_split": {
            f"class_{class_value}_{split}": int(value)
            for (class_value, split), value in frame.groupby(["class", "split"]).size().sort_index().items()
        },
    }


def markdown_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return lines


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
        raise ValueError("Stage 2 audit tables do not match expected input record counts.")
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


def write_report(original: gpd.GeoDataFrame, excluded: gpd.GeoDataFrame, retained: gpd.GeoDataFrame, input_hashes: dict[str, tuple[int, int, str]]) -> None:
    original_counts = counts(original)
    excluded_counts = counts(excluded)
    retained_counts = counts(retained)
    class_split_rows = []
    for class_value in [0, 1]:
        for split in ["train", "val", "test"]:
            class_split_rows.append(
                [
                    class_value,
                    split,
                    int(((excluded["class"] == class_value) & (excluded["split"] == split)).sum()),
                    int(((retained["class"] == class_value) & (retained["split"] == split)).sum()),
                ]
            )
    lines = [
        "# Revision V2 Reference Dataset - 500 m Spatial Separation",
        "",
        "## Original dataset",
        "",
        f"- Source: `{ORIGINAL_GPKG}` (layer `{ORIGINAL_LAYER}`).",
        f"- Total polygons: `{len(original):,}`.",
        f"- CRS: `EPSG:{EPSG}`.",
        f"- Class counts: maize (`class=1`) `{original_counts['class']['1']:,}`; non-maize (`class=0`) `{original_counts['class']['0']:,}`.",
        f"- Split counts: train `{original_counts['split']['train']:,}`; val `{original_counts['split']['val']:,}`; test `{original_counts['split']['test']:,}`.",
        "",
        "## Exclusion rule",
        "",
        "All original polygons located <=500 m from at least one external validation point were removed from the Revision V2 development dataset.",
        "The minimum distances were read from the Stage 2 proximity audit; no distances were recalculated.",
        "",
        "## Excluded polygons",
        "",
        f"- Total excluded: `{len(excluded):,}` (`{100 * len(excluded) / len(original):.2f}%`).",
        f"- By class: maize `{excluded_counts['class'].get('1', 0):,}`; non-maize `{excluded_counts['class'].get('0', 0):,}`.",
        f"- By split: train `{excluded_counts['split'].get('train', 0):,}`; val `{excluded_counts['split'].get('val', 0):,}`; test `{excluded_counts['split'].get('test', 0):,}`.",
        "",
        "## Final Revision V2 dataset",
        "",
        f"- Total retained polygons: `{len(retained):,}`.",
        f"- Class counts: maize `{retained_counts['class']['1']:,}`; non-maize `{retained_counts['class']['0']:,}`.",
        f"- Split counts: train `{retained_counts['split']['train']:,}`; val `{retained_counts['split']['val']:,}`; test `{retained_counts['split']['test']:,}`.",
        "",
        "### Class x split counts",
        "",
    ]
    lines.extend(markdown_table(["Class", "Split", "Excluded", "Retained"], class_split_rows))
    lines.extend(
        [
            "",
            "## Integrity checks",
            "",
            "- No source file was overwritten; source GeoPackage and external-validation GeoPackage hashes were unchanged after the run.",
            "- The external validation dataset was unchanged.",
            "- No replacement polygons were added and original split labels were retained.",
            f"- CRS retained: `EPSG:{EPSG}`.",
            "- All retained and excluded geometries are valid; no duplicate geometries were introduced.",
            f"- Validation confirmed `{len(excluded):,} + {len(retained):,} = {len(original):,}` and no retained polygon has a Stage 2 minimum distance <=500 m.",
            "",
            "## Scientific interpretation",
            "",
            "- This operation reduces direct overlap and immediate spatial proximity between the development reference dataset and the external reference dataset.",
            "- It does not by itself guarantee complete spatial independence.",
            "- The external dataset remains untouched and reserved exclusively for external assessment.",
            "",
            "## Outputs",
            "",
            f"- Revision V2 GeoPackage: `{relative(OUTPUT_GPKG)}` (layer `{OUTPUT_LAYER}`).",
            f"- Exclusion audit GeoPackage: `{relative(EXCLUDED_GPKG)}` (layer `{EXCLUDED_LAYER}`).",
            f"- Exclusion CSV: `{relative(EXCLUSIONS_CSV)}`.",
            "",
            "## Immutable input fingerprints",
            "",
        ]
    )
    for path, (_, _, digest) in input_hashes.items():
        lines.append(f"- `{path}`: `{digest}`.")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    for directory in (AUDIT_DIR, DATA_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    required_inputs = [ORIGINAL_GPKG, EXTERNAL_GPKG, POLYGON_PROXIMITY_CSV, EXTERNAL_AUDIT_CSV]
    if missing := [path for path in required_inputs if not path.exists()]:
        raise FileNotFoundError(f"Required Stage 2/source inputs are missing: {missing}")
    input_hashes = snapshot(required_inputs)
    original = gpd.read_file(ORIGINAL_GPKG, layer=ORIGINAL_LAYER)
    external = gpd.read_file(EXTERNAL_GPKG)
    validate_source(original, external)
    exclusion_table = load_exclusion_table()
    excluded_indices = exclusion_table["original_polygon_index"].astype(int).tolist()
    if min(excluded_indices) < 0 or max(excluded_indices) >= len(original):
        raise ValueError("Stage 2 polygon indices fall outside the original reference layer.")
    excluded = original.iloc[excluded_indices].copy()
    retained = original.drop(original.index[excluded_indices]).copy()
    if len(retained) != EXPECTED_RETAINED or len(excluded) != EXPECTED_EXCLUDED:
        raise RuntimeError("Constructed record counts fail the approved 500 m rule validation.")
    if not excluded[["class", "subclass", "split"]].reset_index(drop=True).equals(
        exclusion_table[["class", "subclass", "split"]].reset_index(drop=True)
    ):
        raise RuntimeError("Source attributes do not agree with the Stage 2 exclusion audit. No output was created.")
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
    retained["revision_v2"] = 1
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
    write_report(original, excluded, retained, input_hashes)
    log = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "threshold_m": THRESHOLD_M,
        "original_polygons": len(original),
        "excluded_polygons": len(excluded),
        "retained_polygons": len(retained),
        "excluded_counts": counts(excluded),
        "retained_counts": counts(retained),
        "source_inputs_preserved": True,
        "outputs": [str(OUTPUT_GPKG), str(EXCLUDED_GPKG), str(EXCLUSIONS_CSV), str(REPORT_MD)],
    }
    LOG_PATH.write_text(json.dumps(log, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps(log, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
