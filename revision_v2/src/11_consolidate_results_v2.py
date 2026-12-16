from __future__ import annotations

from pathlib import Path
import math
import json

import pandas as pd
from municipal_area_v2.common import require_v2_result, sha256_file, validate_municipal_rows


ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "revision_v2/experiment_v2"
MODELS = {
    "random_forest": "Random Forest", "xgboost": "XGBoost", "unet2d": "U-Net 2D",
    "unetpp": "U-Net++", "deeplabv3plus": "DeepLabV3+", "fcn_vgg": "FCN/VGG", "hrnet_lite": "HRNet Lite",
}


def one(frame: pd.DataFrame, where: pd.Series, label: str) -> pd.Series:
    result = frame.loc[where]
    if len(result) != 1:
        raise ValueError(f"Expected one {label} row, found {len(result)}")
    return result.iloc[0]


def main() -> int:
    audit_path = ROOT / "revision_v2/audit/v2_area_wape_provenance.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "PASS" or {row["slug"] for row in audit["models"]} != set(MODELS):
        raise ValueError("Seven-model V2 area/WAPE provenance audit must pass before consolidation.")
    for item in audit["files"]:
        path = require_v2_result(ROOT, Path(item["path"]))
        if sha256_file(path) != item["sha256"]:
            raise ValueError(f"Source changed after provenance audit: {path}")
    for item in audit["references"]:
        if sha256_file(Path(item["path"])) != item["sha256"]:
            raise ValueError(f"PAM reference changed after provenance audit: {item['path']}")
    external = pd.read_csv(V2 / "results/external_validation_v2.csv").set_index("model")
    municipal = pd.read_csv(V2 / "results/municipal_area/municipal_metrics_summary.csv")
    sources = pd.read_csv(V2 / "results/municipal_area/municipal_probability_sources.csv")
    municipal_long = pd.read_csv(V2 / "results/municipal_area/municipal_model_area_long.csv")
    validate_municipal_rows(ROOT, municipal_long)
    rows = []
    for slug, name in MODELS.items():
        run = V2 / "models" / slug / "attempt_001"
        internal = pd.read_csv(run / "evaluation/metrics_by_split_threshold_0p50.csv")
        internal_row = one(internal, internal["split"].eq("primary_test"), f"internal {slug}")
        area = pd.read_csv(V2 / "inference" / slug / "mosaics/mt_clipped/mt_clipped_area_summary.csv")
        area_row = one(area, area["threshold"].astype(str).eq("0p50"), f"area {slug}")
        area_path = require_v2_result(ROOT, Path(area_row["path"]))
        expected_map = (V2 / "inference" / slug / "mosaics/mt_clipped/attempt_001_milho_thr_0p50_mt.tif").resolve()
        if area_path != expected_map:
            raise ValueError(f"Wrong V2 statewide area source: {slug}")
        municipal_row = one(municipal, municipal["model"].eq(name) & municipal["scenario"].eq("A_fixed_0p50"), f"municipal {slug}")
        source = one(sources, sources["model"].eq(name), f"municipal source {slug}")
        expected = (V2 / "inference" / slug / "probability").resolve()
        if Path(source["probability_dir"]).resolve() != expected or int(source["tile_count"]) != 169:
            raise ValueError(f"Invalid V2 municipal source inventory: {slug}")
        local = municipal_long.loc[municipal_long["model"].eq(name)]
        if len(local) != 141 or local["municipality_key"].duplicated().any():
            raise ValueError(f"Invalid municipal coverage: {slug}")
        if not local["threshold"].eq(0.5).all() or not local["scenario"].eq("A_fixed_0p50").all():
            raise ValueError(f"Invalid municipal threshold/scenario: {slug}")
        if any(Path(path).resolve() != expected for path in local["probability_source"].unique()):
            raise ValueError(f"Non-V2 municipal results rejected: {slug}")
        paired = local.loc[local["pam_value_status"].isin(["valid_positive", "valid_zero"])]
        wape = 100 * (paired["mapped_area_ha"] - paired["pam_planted_area_ha"]).abs().sum() / paired["pam_planted_area_ha"].sum()
        if not math.isclose(wape, float(municipal_row["WAPE_percent"]), rel_tol=1e-10):
            raise ValueError(f"Municipal WAPE inconsistent with source rows: {slug}")
        external_row = external.loc[slug]
        rows.append({
            "model": name,
            "internal_OA": internal_row["accuracy"], "internal_precision_UA": internal_row["precision"],
            "internal_recall_PA": internal_row["recall"], "internal_F1": internal_row["f1"], "internal_IoU": internal_row["iou"],
            "external_points_n": external_row["external_points_n"], "external_detected": external_row["external_detected"],
            "external_omitted": external_row["external_omitted"], "external_recall": external_row["external_recall"],
            "mapped_area_ha": area_row["area_ha_mt"], "PAM_area_ha": area_row["reference_area_ha"],
            "state_area_difference_ha": area_row["difference_to_reference_ha"],
            "state_area_difference_pct": area_row["difference_to_reference_percent"], "municipal_WAPE": municipal_row["WAPE_percent"],
        })
    output = V2 / "results/model_results_v2.csv"
    temporary = output.with_suffix(".csv.tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(output)
    record = {
        "status": "PASS",
        "consolidated_file": str(output),
        "consolidated_sha256": sha256_file(output),
        "provenance_audit": str(audit_path),
        "provenance_audit_sha256": sha256_file(audit_path),
    }
    (output.parent / "model_results_v2_provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
