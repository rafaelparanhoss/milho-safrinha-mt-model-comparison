from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats

from common import MODEL_ORDER, MODEL_SLUG, load_municipal_reference, markdown_table, output_dir, repo_root, safe_div
from common import require_v2_result, validate_municipal_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build paired municipal metrics, tables and GeoPackage outputs.")
    parser.add_argument("--output-dir")
    return parser.parse_args()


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
    gpkg = out / "municipal_area_analysis_v2.gpkg"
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


def main() -> int:
    args = parse_args()
    root = repo_root()
    out = Path(args.output_dir).resolve() if args.output_dir else output_dir(root)
    source = out / "municipal_model_area_long.csv"
    require_v2_result(root, source)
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


if __name__ == "__main__":
    raise SystemExit(main())
