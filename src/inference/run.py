from __future__ import annotations

import argparse
import subprocess
import sys


from src.utils.files import ROOT, load_yaml

CONFIG_PATH = ROOT / "configs/inference.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a benchmark stage for one model at threshold 0.50.")
    parser.add_argument("--stage", required=True, choices=("evaluate", "infer", "mosaic", "clip", "map"))
    parser.add_argument("--model", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stages = ("infer", "mosaic", "clip") if args.stage == "map" else (args.stage,)
    for stage in stages:
        status = run_stage(args.model, stage)
        if status:
            return status
    return 0


def run_stage(slug: str, stage: str) -> int:
    cfg = load_yaml(CONFIG_PATH)
    if cfg["threshold"] != 0.5:
        raise ValueError("The benchmark requires threshold 0.50")
    models = cfg["models"]
    if slug not in models:
        raise KeyError(f"Unknown model: {slug}")
    model = models[slug]
    run_dir = ROOT / model["run_dir"]
    artifact = run_dir / model["artifact"]
    if stage in ("evaluate", "infer") and not artifact.is_file():
        raise FileNotFoundError(artifact)
    inference_dir = (ROOT / cfg["inference_root"] / slug).resolve()
    config = str(model["config"])

    if stage == "evaluate":
        script = "src.evaluation.tabular" if model["family"] == "tabular" else "src.evaluation.segmentation"
        command = [sys.executable, "-m", script, "--config", config, "--run-dir", str(run_dir)]
    elif stage == "infer":
        script = "src.inference.tabular" if model["family"] == "tabular" else "src.inference.segmentation"
        artifact_flag = "--model-file" if model["family"] == "tabular" else "--checkpoint"
        command = [sys.executable, "-m", script, "--config", config, "--run-dir", str(run_dir), artifact_flag, str(model["artifact"]), "--output-dir-name", str(inference_dir)]
    elif stage == "mosaic":
        command = [sys.executable, "-m", "src.inference.mosaic", "--run-dir", str(run_dir), "--output-dir-name", str(inference_dir)]
    else:
        command = [sys.executable, "-m", "src.inference.clip", "--run-dir", str(run_dir), "--boundary", str(cfg["boundary"]), "--reference-area-ha", str(cfg["reference_area_ha"]), "--output-dir-name", str(inference_dir)]
    print(" ".join(command))
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
