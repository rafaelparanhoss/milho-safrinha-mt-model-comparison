"""Run spatial comparisons from verified outputs or a separate directory of classified maps."""
import argparse
import json
from pathlib import Path

import rasterio

from src.inference.clip import measure
from src.models.catalog import MODEL_ORDER, MODEL_SLUG
from src.spatial_analysis import agreement, fragmentation
from src.utils.files import ROOT, CHECKS, sha256_file
from src.utils.maps import state_maps


def inputs(maps_dir):
    if [MODEL_SLUG[m] for m in MODEL_ORDER] != [
        "unet2d", "unetpp", "deeplabv3plus", "fcn_vgg", "hrnet_lite", "random_forest", "xgboost"
    ]:
        raise ValueError("Unexpected model order for the seven-bit spatial analysis")
    maps = state_maps(maps_dir)
    if maps_dir is None:
        audit = json.loads((CHECKS / "statewide_area_verification.json").read_text(encoding="utf8"))
        if audit["status"] != "PASS" or [m["slug"] for m in audit["models"]] != list(maps):
            raise ValueError("Expected seven verified maps in bit order")
        hashes = {f["path"]: f["sha256"] for f in audit["files"]}
        models = audit["models"]
        for record in models:
            path = maps[record["slug"]]
            if path != Path(record["state_map"]) or sha256_file(path) != hashes[str(path)]:
                raise ValueError(f"Source differs from statewide verification: {path}")
            record.update(state_map=path, sha256=hashes[str(path)])
        return models

    # Cross-check components and joint patterns against independently measured binary areas.
    models = []
    for name, (slug, path) in zip(MODEL_ORDER, maps.items()):
        with rasterio.open(path) as src:
            if (src.count != 1 or src.crs.to_epsg() != 4326 or src.nodata != 255
                    or src.dtypes != ("uint8",)):
                raise ValueError(f"Expected one EPSG:4326 UInt8 band with nodata 255: {path}")
            for _, window in src.block_windows(1):
                a = src.read(1, window=window)
                if ((a > 1) & (a != 255)).any():
                    raise ValueError(f"Unexpected binary classes: {path}")
        pixels, ha, _ = measure(path)
        models.append(dict(model=name, slug=slug, state_map=path, state_pixels=pixels,
                           state_area_ha=ha, sha256=sha256_file(path)))
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps-dir", type=Path, help="Standalone input: seven <slug>.tif files at threshold 0.50")
    parser.add_argument("--stage", choices=["all", "agreement", "location", "fragmentation"], default="all")
    args = parser.parse_args()
    directory = ROOT / ("outputs/standalone/spatial" if args.maps_dir else "outputs/spatial")
    directory.mkdir(parents=True, exist_ok=True)
    if args.stage == "location":
        return agreement.location(directory)
    models = inputs(args.maps_dir)
    signature = {m["slug"]: m["sha256"] for m in models}
    cache = directory / "map_hashes.json"
    if cache.exists() and json.loads(cache.read_text()) != signature:
        raise ValueError(f"Different source maps: use a clean output directory, not {directory}")
    cache.write_text(json.dumps(signature, indent=2))
    if args.stage in ("all", "agreement"):
        boundaries = directory / "municipal_hashes.json"
        hashes = {p.name: sha256_file(p) for p in agreement.munfile.parent.glob("MT_Join_2023.*")}
        if not agreement.munfile.is_file():
            raise FileNotFoundError(agreement.munfile)
        if boundaries.exists() and json.loads(boundaries.read_text()) != hashes:
            raise ValueError("Municipal boundaries changed; do not reuse cached agreement stripes")
        boundaries.write_text(json.dumps(hashes, indent=2))
        agreement.run(models, directory)
        agreement.location(directory)
    if args.stage in ("all", "fragmentation"):
        fragmentation.run(models, directory)


if __name__ == "__main__":
    main()
