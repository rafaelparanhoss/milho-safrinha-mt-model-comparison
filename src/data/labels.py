from __future__ import annotations

from src.utils.files import ROOT, load_yaml

import argparse
import json
import re
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
from rasterio.features import rasterize
from shapely.geometry import box


SPLITS = {"train": 1, "test": 2, "val": 3}
TILE_RE = re.compile(r"(x[-+]?\d+(?:p\d+)?_y[-+]?\d+(?:p\d+)?)", re.I)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rasterize the polygon splits on the Input25 grid.")
    parser.add_argument("--config", default="configs/labels.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def tile_id(path: Path) -> str:
    matches = TILE_RE.findall(path.stem)
    return matches[-1].lower()


def main(argv=None) -> int:
    args = parse_args(argv)
    root = ROOT
    config = load_yaml(root / args.config)
    samples_path = root / config["samples_split_gpkg"]
    if not samples_path.exists():
        raise FileNotFoundError(f"Create the processed split first: {samples_path}")
    samples = gpd.read_file(samples_path, layer=config["samples_split_layer"])
    output_dir = root / config["gt_dir"]
    manifest_dir = root / config["manifest_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for input_path in sorted((root / config["input_dir"]).glob("*.tif")):
        with rasterio.open(input_path) as src:
            local = samples.to_crs(src.crs)
            local = local[local.geometry.intersects(box(*src.bounds))]
            output_path = output_dir / f"gt_{tile_id(input_path)}.tif"
            if local.empty:
                status = "no_samples"
            elif args.dry_run:
                status = "dry_run"
            elif output_path.exists() and not args.overwrite:
                status = "skipped_existing"
            else:
                status = "created"
                profile = src.profile.copy()
                profile.update(driver="GTiff", count=3, dtype="uint8", nodata=255, compress="deflate", tiled=True)
                with rasterio.open(output_path, "w", **profile) as dst:
                    for split, band in SPLITS.items():
                        selected = local[local[config["split_field"]] == split]
                        array = rasterize(
                            zip(selected.geometry, selected[config["class_field"]].astype(int)),
                            out_shape=(src.height, src.width),
                            transform=src.transform,
                            fill=int(config["ignore_value"]),
                            dtype="uint8",
                            all_touched=bool(config["rasterize"]["all_touched"]),
                        )
                        dst.write(array, band)
                        dst.set_band_description(band, f"gt_{split}")
            rows.append(
                {
                    "tile_id": tile_id(input_path),
                    "input_path": str(input_path),
                    "gt_path": str(output_path),
                    "n_samples": len(local),
                    "n_train": int((local[config["split_field"]] == "train").sum()) if len(local) else 0,
                    "n_test": int((local[config["split_field"]] == "test").sum()) if len(local) else 0,
                    "n_val": int((local[config["split_field"]] == "val").sum()) if len(local) else 0,
                    "status": status,
                }
            )
    manifest = pd.DataFrame(rows)
    manifest_path = manifest_dir / "gt_rasterization_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    summary = {
        "input_tiles": len(manifest),
        "tiles_with_samples": int((manifest["n_samples"] > 0).sum()),
        "status": manifest["status"].value_counts().to_dict(),
        "manifest": str(manifest_path),
    }
    (manifest_dir / "gt_rasterization_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
