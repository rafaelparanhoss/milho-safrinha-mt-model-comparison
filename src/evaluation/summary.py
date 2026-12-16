"""Read-only raster verification and post-recalculation municipal provenance gates."""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from src.utils.files import ROOT, OUTPUTS, CHECKS as AUDIT, sha256_file, load_yaml
from src.utils.raster import geodesic_row_pixel_areas
from src.evaluation.municipal import paired_metrics
from src.models.catalog import MODEL_ORDER, MODEL_SLUG, REPORT_ORDER
from src.evaluation.municipal_inputs import (PAM_STATE_AREA_HA,
                    probability_paths_by_model, require_benchmark_source,
                    validate_municipal_rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def resolved(value):
    return require_benchmark_source(ROOT, ROOT / value)


def checked_file(path):
    require_benchmark_source(ROOT, path)
    require(path.is_file(), f"Missing benchmark source: {path}")
    return {"path": str(path), "sha256": sha256_file(path)}


def single(frame, column, value):
    selected = frame.loc[frame[column].eq(value)]
    require(len(selected) == 1, f"Expected one {column}={value} row")
    return selected.iloc[0]


def verify_statewide():
    sources = probability_paths_by_model(ROOT)
    rows, files = [], []
    for name in MODEL_ORDER:
        slug = MODEL_SLUG[name]
        print(f"Verifying existing statewide map: {name}", flush=True)
        inference = OUTPUTS / "inference" / slug
        run = OUTPUTS / "models" / slug / "attempt_001"
        summary_path = inference / "full_inference_summary.json"
        summary = read_json(summary_path)
        require(summary["status"] == "OK" and summary["n_inputs"] == 169, f"Incomplete inference: {slug}")
        require(resolved(summary["run_dir"]) == run.resolve(), f"Wrong inference run: {slug}")
        artifact = resolved(summary.get("checkpoint", summary.get("model")))
        require(artifact.parent == run.resolve() and artifact.is_file(), f"Wrong checkpoint: {slug}")
        cfg_path = resolved(summary["config"])
        cfg = load_yaml(cfg_path)
        require(cfg_path == ROOT / "configs/models" / f"{slug}.yaml", f"Wrong model configuration: {slug}")
        require(resolved(cfg["shards_dir"]) == (OUTPUTS / "shards").resolve(), f"Wrong development shards: {slug}")
        files.extend([checked_file(summary_path), checked_file(cfg_path), checked_file(artifact)])
        folder = inference / "mosaics/mt_clipped"
        area_csv = folder / "mt_clipped_area_summary.csv"
        area = single(pd.read_csv(area_csv), "threshold", "0p50")
        map_path = resolved(area["path"])
        require(map_path == (folder / "attempt_001_milho_thr_0p50_mt.tif").resolve(), f"Wrong map: {slug}")
        metadata = read_json(folder / "mt_clipped_area_summary.json")
        require(resolved(metadata["run_dir"]) == run.resolve(), f"Wrong clip run: {slug}")
        boundary = ROOT / "data/vector/limits/mt_boundary.gpkg"
        require((ROOT / metadata["boundary"]).resolve() == boundary.resolve(), f"Wrong state boundary: {slug}")
        mosaic_summary = read_json(inference / "mosaics/mosaic_summary.json")
        mosaic_row = next(row for row in mosaic_summary["results"] if row["threshold"] == "0p50")
        require(mosaic_row["n_tiles"] == 169, f"Incomplete mosaic: {slug}")
        require(resolved(mosaic_row["binary_mosaic"]) == (inference / "mosaics/attempt_001_binary_thr_0p50_mosaic.tif").resolve(), f"Wrong mosaic: {slug}")
        pixels, area_m2, compared, mismatches, checked_tiles = 0, 0.0, 0, 0, 0
        with rasterio.open(map_path) as state:
            require(state.count == 1 and state.nodata == 255, f"Wrong binary encoding: {slug}")
            weights = geodesic_row_pixel_areas(state)
            for _, window in state.block_windows(1):
                values = state.read(1, window=window)
                require(np.isin(values, [0, 1, 255]).all(), f"Invalid binary values: {slug}")
                counts = (values == 1).sum(axis=1)
                start = int(window.row_off)
                pixels += int(counts.sum())
                area_m2 += float(np.dot(counts, weights[start:start + len(counts)]))
            # Deterministic interior windows avoid adjacent-tile overlap selection.
            for tile_path in sources[name].values():
                tile_compared = 0
                with rasterio.open(tile_path) as tile:
                    require(tile.crs == state.crs, f"Tile/map CRS mismatch: {slug}")
                    for rf in (0.2, 0.5, 0.8):
                        for cf in (0.2, 0.5, 0.8):
                            row, col = int(tile.height * rf), int(tile.width * cf)
                            tw = Window(col, row, 32, 32)
                            x, y = tile.xy(row, col)
                            sr, sc = state.index(x, y)
                            if sr < 0 or sc < 0 or sr + 32 > state.height or sc + 32 > state.width:
                                continue
                            sx, sy = state.xy(sr, sc)
                            require(abs(sx-x) < abs(state.transform.a)*1e-5 and abs(sy-y) < abs(state.transform.e)*1e-5,
                                    f"Tile/map grid mismatch: {slug}")
                            prediction = tile.read(1, window=tw)
                            binary = state.read(1, window=Window(sc, sr, 32, 32))
                            valid = (binary != 255) & np.isfinite(prediction) & (prediction != tile.nodata)
                            require(not ((binary != 255) & ~valid).any(), f"Unbacked state pixels: {slug}")
                            count = int(valid.sum())
                            tile_compared += count
                            compared += count
                            mismatches += int((binary[valid] != (prediction[valid] >= 0.50)).sum())
                checked_tiles += int(tile_compared > 0)
        measured = area_m2 / 10000
        require(compared > 50000 and mismatches == 0, f"Prediction/map disagreement: {slug}: {mismatches}/{compared}")
        require(pixels == int(area["pixel_count_class_1"]), f"State pixel-count mismatch: {slug}")
        require(math.isclose(measured, area["area_ha_mt"], abs_tol=1e-5), f"State area mismatch: {slug}")
        require(area["reference_area_ha"] == PAM_STATE_AREA_HA, f"Changed PAM state reference: {slug}")
        require(math.isclose(area["difference_to_reference_ha"], measured - PAM_STATE_AREA_HA, abs_tol=1e-5), f"State difference mismatch: {slug}")
        require(math.isclose(area["difference_to_reference_percent"], 100 * (measured/PAM_STATE_AREA_HA - 1), abs_tol=1e-8), f"State percentage mismatch: {slug}")
        # Inspect existing internal/external evaluations; do not execute either evaluation.
        evaluation = run / "evaluation"
        ev = read_json(evaluation / "evaluation_summary.json")
        require(resolved(ev["run_dir"]) == run.resolve(), f"Wrong internal evaluation run: {slug}")
        ev_artifact = ev.get("checkpoint", ev.get("model_path", ev.get("model", ev.get("model_file"))))
        require(ev_artifact is not None and resolved(ev_artifact) == artifact, f"Wrong internal evaluation artifact: {slug}")
        metric_path = evaluation / "metrics_by_split_threshold_0p50.csv"
        internal = single(pd.read_csv(metric_path), "split", "primary_test")
        tp, fp, tn, fn = (float(internal[k]) for k in ("tp", "fp", "tn", "fn"))
        expected = {"precision": tp/(tp+fp), "recall": tp/(tp+fn), "f1": 2*tp/(2*tp+fp+fn),
                    "iou": tp/(tp+fp+fn), "accuracy": (tp+tn)/(tp+fp+tn+fn)}
        for metric, value in expected.items():
            require(math.isclose(internal[metric], value, rel_tol=1e-10), f"Internal metric inconsistency: {slug}/{metric}")
        external_path = OUTPUTS / "results/external_validation.csv"
        ext = single(pd.read_csv(external_path), "model", slug)
        require(resolved(ext["map_path"]) == map_path and ext["threshold"] == 0.5, f"Wrong external map: {slug}")
        require(ext["external_points_n"] == 551 and ext["external_detected"] + ext["external_omitted"] == 551, f"Wrong external counts: {slug}")
        require(math.isclose(ext["external_recall"], ext["external_detected"]/551, rel_tol=1e-10), f"External arithmetic mismatch: {slug}")
        files.extend(checked_file(p) for p in (area_csv, map_path, metric_path, evaluation / "evaluation_summary.json", external_path,
                                               folder / "mt_clipped_area_summary.json", inference / "mosaics/mosaic_summary.json"))
        rows.append({"model": name, "slug": slug, "state_area_ha": measured, "state_pixels": pixels,
                     "state_map": str(map_path), "sampled_pixels_compared_to_probabilities": compared,
                     "sampled_tiles_inside_mt": checked_tiles, "sample_mismatches": mismatches,
                     "statewide_provenance": "PASS", "internal_external_source_checks": "PASS"})
        print(f"PASS {name}: {measured:.6f} ha; {compared} sampled pixels, {mismatches} mismatches", flush=True)
    payload = {"status": "PASS", "generated_utc": datetime.now(timezone.utc).isoformat(), "models": rows, "files": files}
    (AUDIT / "statewide_area_verification.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def finish():
    state = read_json(AUDIT / "statewide_area_verification.json")
    require(state["status"] == "PASS" and len(state["models"]) == 7, "State audit incomplete")
    for item in state["files"]:
        require(sha256_file(Path(item["path"])) == item["sha256"], f"Changed source since state audit: {item['path']}")
    out = OUTPUTS / "results/municipal_area"
    long_path = out / "municipal_model_area_long.csv"
    long = pd.read_csv(long_path)
    validate_municipal_rows(ROOT, long)
    metrics = pd.read_csv(out / "municipal_metrics_summary.csv")
    inventory = pd.read_csv(out / "municipal_probability_sources.csv")
    records = []
    for row in state["models"]:
        name, slug = row["model"], row["slug"]
        group = long.loc[long["model"].eq(name)]
        recalculated = paired_metrics(group)
        saved = single(metrics, "model", name)
        inv = single(inventory, "model", name)
        require(resolved(inv["probability_dir"]) == (OUTPUTS / "inference" / slug / "probability").resolve() and inv["tile_count"] == 169,
                f"Wrong municipal inventory: {slug}")
        for field, value in recalculated.items():
            require(math.isclose(float(saved[field]), float(value), rel_tol=1e-9, abs_tol=1e-7), f"Municipal metric mismatch: {slug}/{field}")
        require(saved["n_municipalities"] == 123, f"PAM paired subset changed: {slug}")
        records.append({**row, "threshold": 0.5,
                        "corrected_WAPE_percent": saved["WAPE_percent"], "municipal_provenance": "PASS",
                        "municipal_sum_ha": saved["mapped_area_sum_all_municipalities_ha"],
                        "municipal_minus_state_ha": saved["mapped_area_sum_all_municipalities_ha"] - row["state_area_ha"],
                        "paired_municipalities": 123, "probability_source": inv["probability_dir"]})
    files = state["files"] + [checked_file(p) for p in out.iterdir() if p.is_file()]
    reference_files = sorted((ROOT / "data/vector").glob("MT_Join_2023.*"))
    references = [{"path": str(p), "sha256": sha256_file(p)} for p in reference_files]
    payload = {"status": "PASS", "generated_utc": datetime.now(timezone.utc).isoformat(), "models": records,
               "files": files, "references": references}
    (AUDIT / "area_wape_provenance.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(records).to_csv(AUDIT / "area_wape_provenance.csv", index=False)


MODELS = {slug: name for name, slug in MODEL_SLUG.items()}


def one(frame: pd.DataFrame, where: pd.Series, label: str) -> pd.Series:
    result = frame.loc[where]
    if len(result) != 1:
        raise ValueError(f"Expected one {label} row, found {len(result)}")
    return result.iloc[0]


def consolidate() -> int:
    audit_path = ROOT / "outputs/checks/area_wape_provenance.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "PASS" or {row["slug"] for row in audit["models"]} != set(MODELS):
        raise ValueError("Seven-model benchmark area/WAPE provenance audit must pass before consolidation.")
    for item in audit["files"]:
        path = require_benchmark_source(ROOT, Path(item["path"]))
        if sha256_file(path) != item["sha256"]:
            raise ValueError(f"Source changed after provenance audit: {path}")
    for item in audit["references"]:
        if sha256_file(Path(item["path"])) != item["sha256"]:
            raise ValueError(f"PAM reference changed after provenance audit: {item['path']}")
    external = pd.read_csv(OUTPUTS / "results/external_validation.csv").set_index("model")
    municipal = pd.read_csv(OUTPUTS / "results/municipal_area/municipal_metrics_summary.csv")
    sources = pd.read_csv(OUTPUTS / "results/municipal_area/municipal_probability_sources.csv")
    municipal_long = pd.read_csv(OUTPUTS / "results/municipal_area/municipal_model_area_long.csv")
    validate_municipal_rows(ROOT, municipal_long)
    rows = []
    for slug in REPORT_ORDER:
        name = MODELS[slug]
        run = OUTPUTS / "models" / slug / "attempt_001"
        internal = pd.read_csv(run / "evaluation/metrics_by_split_threshold_0p50.csv")
        internal_row = one(internal, internal["split"].eq("primary_test"), f"internal {slug}")
        area = pd.read_csv(OUTPUTS / "inference" / slug / "mosaics/mt_clipped/mt_clipped_area_summary.csv")
        area_row = one(area, area["threshold"].astype(str).eq("0p50"), f"area {slug}")
        area_path = require_benchmark_source(ROOT, Path(area_row["path"]))
        expected_map = (OUTPUTS / "inference" / slug / "mosaics/mt_clipped/attempt_001_milho_thr_0p50_mt.tif").resolve()
        if area_path != expected_map:
            raise ValueError(f"Wrong benchmark statewide area source: {slug}")
        municipal_row = one(municipal, municipal["model"].eq(name) & municipal["scenario"].eq("A_fixed_0p50"), f"municipal {slug}")
        source = one(sources, sources["model"].eq(name), f"municipal source {slug}")
        expected = (OUTPUTS / "inference" / slug / "probability").resolve()
        if Path(source["probability_dir"]).resolve() != expected or int(source["tile_count"]) != 169:
            raise ValueError(f"Invalid benchmark municipal source inventory: {slug}")
        local = municipal_long.loc[municipal_long["model"].eq(name)]
        if len(local) != 141 or local["municipality_key"].duplicated().any():
            raise ValueError(f"Invalid municipal coverage: {slug}")
        if not local["threshold"].eq(0.5).all() or not local["scenario"].eq("A_fixed_0p50").all():
            raise ValueError(f"Invalid municipal threshold/scenario: {slug}")
        if any(Path(path).resolve() != expected for path in local["probability_source"].unique()):
            raise ValueError(f"Non-benchmark municipal results rejected: {slug}")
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
    output = OUTPUTS / "results/model_results.csv"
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
    (output.parent / "model_results_provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(output)
    return 0


def main():
    parser = argparse.ArgumentParser(description="Verify and consolidate all seven model results.")
    parser.add_argument("--stage", choices=["statewide", "municipal", "summary", "all"], default="all")
    args = parser.parse_args()
    AUDIT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "statewide"):
        verify_statewide()
    if args.stage in ("all", "municipal"):
        finish()
    if args.stage in ("all", "summary"):
        return consolidate()


if __name__ == "__main__":
    raise SystemExit(main())
