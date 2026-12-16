from __future__ import annotations

"""Preflight and dispatch the unchanged V1 shard generator for Revision V2."""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate isolated Revision V2 shards with V1 logic.")
    parser.add_argument("--config", default="revision_v2/experiment_v2/configs/patches_revision_v2_500m.yaml")
    parser.add_argument("--overwrite", action="store_true", help="Replace only existing Revision V2 shard files.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    manifest = pd.read_csv(root / "revision_v2/experiment_v2/manifests/gt_rasterization_manifest.csv")
    eligible = manifest.loc[manifest["n_samples"].gt(0)].copy()
    missing_inputs = [Path(value) for value in eligible["input_path"] if not Path(value).exists()]
    if missing_inputs:
        raise FileNotFoundError(
            f"Revision V2 shard generation requires the original 25-channel Input25 TIFFs. "
            f"Missing {len(missing_inputs)} source tiles; example: {missing_inputs[0]}"
        )
    command = [
        sys.executable,
        str(root / "src/v3_direct/04_make_shards.py"),
        "--config",
        args.config,
    ]
    if args.overwrite:
        command.append("--overwrite")
    return subprocess.run(command, cwd=root, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
