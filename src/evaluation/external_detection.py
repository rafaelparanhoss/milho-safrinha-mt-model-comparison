from __future__ import annotations

import json
import argparse
from src.utils.maps import state_maps
from src.utils.files import ROOT, OUTPUTS
from src.models.catalog import REPORT_ORDER
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio


POINTS = ROOT / "data/processed/external_validation_mt_2023_candidate.gpkg"


def main() -> int:
    parser = argparse.ArgumentParser(description="Detection on 551 external maize points.")
    parser.add_argument("--maps-dir", type=Path, help="Directory with one <slug>.tif per classifier")
    args = parser.parse_args()
    maps = state_maps(args.maps_dir)
    points = gpd.read_file(POINTS)
    if len(points) != 551:
        raise ValueError(f"Expected 551 external points, found {len(points)}")
    rows = []
    for model in REPORT_ORDER:
        path = maps[model]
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
    results = OUTPUTS / "results" if args.maps_dir is None else ROOT / "outputs/standalone"
    results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(results / "external_validation.csv", index=False)
    (results / "external_validation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
