from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import rasterio


TILE_RE = re.compile(r"(x-?\d+p\d+_y-?\d+p\d+)", re.I)
# Historical descriptions, not a remapping of source indices. See docs/inputs.md.
NEW_BAND_NAMES = [
    "BLUE_opt_apr01_may15",
    "GREEN_opt_apr01_may15",
    "RED_opt_apr01_may15",
    "NIR_opt_apr01_may15",
    "SWIR1_opt_apr01_may15",
    "SWIR2_opt_apr01_may15",
    "EVI2_opt_apr01_may15",
    "BLUE_opt_mar01_may31",
    "GREEN_opt_mar01_may31",
    "RED_opt_mar01_may31",
    "NIR_opt_mar01_may31",
    "SWIR1_opt_mar01_may31",
    "SWIR2_opt_mar01_may31",
    "EVI2_opt_mar01_may31",
    "VV_sar_mar",
    "VH_sar_mar",
    "VV_VH_sar_mar",
    "VV_sar_apr",
    "VH_sar_apr",
    "VV_VH_sar_apr",
    "VV_sar_may",
    "VH_sar_may",
    "VV_VH_sar_may",
    "vc_opt_apr01_may15",
    "vc_opt_mar01_may31",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Input25 with Apr01-May15 optical block substituted from Input8.")
    parser.add_argument("--input25-dir", default="data/v3/raw/input25")
    parser.add_argument("--input8-dir", default="data/v3/raw/input8_extra")
    parser.add_argument("--output-dir", default="data/v3/raw/input25_subst_apr01may15")
    parser.add_argument("--manifest-csv", default="outputs/reports/input25_subst_apr01may15_manifest.csv")
    parser.add_argument("--summary-md", default="outputs/reports/input25_subst_apr01may15_summary.md")
    parser.add_argument("--expected-tiles", type=int, default=169)
    parser.add_argument("--transform-tolerance", type=float, default=1.0e-9)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def tile_id(path: Path) -> str:
    match = TILE_RE.search(path.stem)
    return match.group(1).lower() if match else path.stem.lower()


def aligned(input25: rasterio.DatasetReader, input8: rasterio.DatasetReader, tolerance: float) -> bool:
    return (
        input25.crs == input8.crs
        and input25.width == input8.width
        and input25.height == input8.height
        and all(abs(a - b) <= tolerance for a, b in zip(tuple(input25.transform)[:6], tuple(input8.transform)[:6]))
    )


def build_tile(input25_path: Path, input8_path: Path, output_path: Path, tolerance: float) -> dict[str, object]:
    with rasterio.open(input25_path) as input25, rasterio.open(input8_path) as input8:
        if input25.count != 25:
            raise ValueError(f"Input25 must have 25 bands: {input25_path}")
        if input8.count != 8:
            raise ValueError(f"Input8 must have 8 bands: {input8_path}")
        if not aligned(input25, input8, tolerance):
            raise ValueError(f"Input8 grid is not aligned with Input25 for {tile_id(input25_path)}")
        profile = input25.profile.copy()
        profile.update(driver="GTiff", count=25, dtype="uint16", compress="deflate", tiled=True, BIGTIFF="IF_SAFER")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, "w", **profile) as dst:
            for dst_band, src_band in enumerate(range(1, 8), start=1):
                dst.write(input8.read(src_band), dst_band)
            for dst_band, src_band in enumerate(range(8, 24), start=8):
                dst.write(input25.read(src_band), dst_band)
            dst.write(input8.read(8), 24)
            dst.write(input25.read(25), 25)
            for band, name in enumerate(NEW_BAND_NAMES, start=1):
                dst.set_band_description(band, name)
        return {
            "width": input25.width,
            "height": input25.height,
            "crs": str(input25.crs),
            "dtype": "|".join(input25.dtypes),
            "transform": repr(input25.transform),
        }


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parents[2]
    input25_dir = root / args.input25_dir
    input8_dir = root / args.input8_dir
    output_dir = root / args.output_dir
    manifest_csv = root / args.manifest_csv
    summary_md = root / args.summary_md
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_md.parent.mkdir(parents=True, exist_ok=True)

    input25 = {tile_id(path): path for path in sorted(input25_dir.glob("*.tif"))}
    input8 = {tile_id(path): path for path in sorted(input8_dir.glob("*.tif"))}
    missing_input8 = sorted(set(input25) - set(input8))
    extra_input8 = sorted(set(input8) - set(input25))
    existing_outputs = sorted(output_dir.glob("*.tif")) if output_dir.exists() else []
    blockers = []
    if len(input25) != args.expected_tiles:
        blockers.append(f"Input25 has {len(input25)} tiles; expected {args.expected_tiles}")
    if len(input8) != args.expected_tiles:
        blockers.append(f"Input8 has {len(input8)} tiles; expected {args.expected_tiles}")
    if missing_input8:
        blockers.append(f"Input8 missing {len(missing_input8)} Input25 tile IDs")
    if extra_input8:
        blockers.append(f"Input8 has {len(extra_input8)} extra tile IDs")
    if existing_outputs and not args.overwrite and not args.dry_run:
        blockers.append(f"Output directory already has {len(existing_outputs)} tif files; use --overwrite")

    rows = []
    for tid in sorted(input25):
        output = output_dir / input25[tid].name
        row = {
            "tile_id": tid,
            "input25_path": str(input25[tid]),
            "input8_path": str(input8[tid]) if tid in input8 else "",
            "output_path": str(output),
            "status": "pending",
        }
        if tid not in input8:
            row["status"] = "missing_input8"
        elif blockers:
            row["status"] = "blocked_precheck"
        elif args.dry_run:
            try:
                with rasterio.open(input25[tid]) as input25_src, rasterio.open(input8[tid]) as input8_src:
                    row["status"] = "dry_run_ok" if aligned(input25_src, input8_src, args.transform_tolerance) else "grid_mismatch"
                    row.update({"width": input25_src.width, "height": input25_src.height, "crs": str(input25_src.crs)})
            except Exception as exc:
                row["status"] = f"{type(exc).__name__}: {exc}"
        else:
            try:
                if output.exists() and args.overwrite:
                    output.unlink()
                row.update(build_tile(input25[tid], input8[tid], output, args.transform_tolerance))
                row["status"] = "created"
            except Exception as exc:
                row["status"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame.to_csv(manifest_csv, index=False)
    created = int(frame["status"].eq("created").sum()) if "status" in frame else 0
    dry_ok = int(frame["status"].eq("dry_run_ok").sum()) if "status" in frame else 0
    summary = {
        "input25_tiles": len(input25),
        "input8_tiles": len(input8),
        "expected_tiles": args.expected_tiles,
        "missing_input8": missing_input8,
        "extra_input8": extra_input8,
        "dry_run": args.dry_run,
        "created": created,
        "dry_run_ok": dry_ok,
        "status_counts": frame["status"].value_counts().to_dict(),
        "blockers": blockers,
    }
    lines = [
        "# Input25 substituted Apr01-May15 summary",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "## Band order",
        "",
        *[f"{index:02d}. {name}" for index, name in enumerate(NEW_BAND_NAMES, start=1)],
    ]
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if not blockers and (args.dry_run or created == args.expected_tiles) else 2


if __name__ == "__main__":
    raise SystemExit(main())
