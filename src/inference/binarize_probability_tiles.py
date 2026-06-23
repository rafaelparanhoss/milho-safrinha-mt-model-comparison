from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm

PIXEL_AREA_M2 = 900.0
COORD_RE = re.compile(r"(x[-+]?\d+(?:[p.]\d+)?_y[-+]?\d+(?:[p.]\d+)?)", re.I)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Binarize existing probability tiles at common thresholds.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.25, 0.50, 0.70])
    parser.add_argument("--output-dir-name", default="full_inference")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def relative(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def label(threshold: float) -> str:
    return f"{threshold:.2f}".replace(".", "p")


def tile_id(path: Path) -> str:
    matches = COORD_RE.findall(path.stem)
    return matches[-1].lower() if matches else path.stem


def output_profile(src: rasterio.DatasetReader) -> dict[str, Any]:
    profile = src.profile.copy()
    profile.update(
        driver="GTiff", count=1, dtype="uint8", nodata=255, tiled=True,
        blockxsize=512, blockysize=512, compress="deflate", BIGTIFF="IF_SAFER",
    )
    return profile


def main() -> int:
    args = parse_args()
    base = root()
    run_dir = resolve(base, args.run_dir)
    inference_dir = run_dir / args.output_dir_name
    probability_dir = inference_dir / "probability"
    probability_paths = sorted(probability_dir.glob("*.tif"))
    if not probability_paths:
        raise FileNotFoundError(f"No probability tiles found in {probability_dir}")
    thresholds = sorted(set(float(value) for value in args.thresholds))
    directories = {threshold: inference_dir / f"binary_thr_{label(threshold)}" for threshold in thresholds}
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    created = skipped = 0
    for probability_path in tqdm(probability_paths, desc="Binarizing probabilities", unit="tile"):
        outputs = {threshold: directory / probability_path.name for threshold, directory in directories.items()}
        if not args.overwrite and all(path.exists() for path in outputs.values()):
            skipped += 1
        with rasterio.open(probability_path) as src:
            destinations = {}
            for threshold, path in outputs.items():
                if args.overwrite or not path.exists():
                    destinations[threshold] = rasterio.open(path, "w", **output_profile(src))
            try:
                counts = {threshold: 0 for threshold in thresholds}
                valid_pixels = 0
                for _, window in src.block_windows(1):
                    probability = src.read(1, window=window)
                    valid = np.isfinite(probability)
                    if src.nodata is not None:
                        valid &= probability != src.nodata
                    valid_pixels += int(valid.sum())
                    for threshold in thresholds:
                        binary = np.full(probability.shape, 255, dtype="uint8")
                        binary[valid] = (probability[valid] >= threshold).astype("uint8")
                        counts[threshold] += int((binary == 1).sum())
                        if threshold in destinations:
                            destinations[threshold].write(binary, 1, window=window)
                if destinations:
                    created += 1
                for threshold in thresholds:
                    positive = counts[threshold]
                    rows.append({
                        "run_dir": relative(run_dir, base), "tile_id": tile_id(probability_path),
                        "threshold": threshold, "positive_pixels": positive,
                        "area_ha": positive * PIXEL_AREA_M2 / 10000.0,
                        "fraction_positive": positive / valid_pixels if valid_pixels else 0.0,
                        "output_path": relative(outputs[threshold], base),
                    })
            finally:
                for destination in destinations.values():
                    destination.close()

    pd.DataFrame(rows).to_csv(inference_dir / "binarized_area_by_tile.csv", index=False)
    summary = {
        "status": "OK", "run_dir": relative(run_dir, base), "n_probability_tiles": len(probability_paths),
        "thresholds": thresholds, "n_tiles_written_or_updated": created, "n_tiles_already_complete": skipped,
        "outputs": {label(threshold): relative(directory, base) for threshold, directory in directories.items()},
    }
    (inference_dir / "binarize_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
