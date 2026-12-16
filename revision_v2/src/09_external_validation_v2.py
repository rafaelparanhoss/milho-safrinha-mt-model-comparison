from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "revision_v2/experiment_v2"
POINTS = ROOT / "revision_v2/data_processed/external_validation_mt_2023_candidate.gpkg"
MODELS = ("random_forest", "xgboost", "unet2d", "unetpp", "deeplabv3plus", "fcn_vgg", "hrnet_lite")


def map_path(model: str) -> Path:
    folder = V2 / "inference" / model / "mosaics" / "mt_clipped"
    paths = sorted(folder.glob("*_milho_thr_0p50_mt.tif"))
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one threshold-0.50 MT map for {model}: {folder}")
    return paths[0]


def main() -> int:
    points = gpd.read_file(POINTS)
    if len(points) != 551:
        raise ValueError(f"Expected 551 external points, found {len(points)}")
    rows = []
    for model in MODELS:
        path = map_path(model)
        with rasterio.open(path) as src:
            sampled = points.to_crs(src.crs)
            values = [value[0] for value in src.sample(((geometry.x, geometry.y) for geometry in sampled.geometry))]
            valid = [value for value in values if value != src.nodata and value != 255]
        detected = int(sum(value == 1 for value in valid))
        rows.append({
            "model": model,
            "external_points_n": len(valid),
            "external_detected": detected,
            "external_omitted": int(len(valid) - detected),
            "external_recall": detected / len(valid) if valid else None,
            "threshold": 0.50,
            "map_path": str(path),
            "note": "Maize-only external reference: recall/detection only; no precision, specificity, OA, F1, or confusion matrix.",
        })
    results = V2 / "results"
    results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(results / "external_validation_v2.csv", index=False)
    (results / "external_validation_v2.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
