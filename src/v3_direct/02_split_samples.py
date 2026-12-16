from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a deterministic stratified split for the direct V3 samples.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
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


if __name__ == "__main__":
    raise SystemExit(main())
