from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "revision_v2/experiment_v2/configs/inference_v2.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a benchmark stage for one model at threshold 0.50.")
    parser.add_argument("--stage", required=True, choices=("evaluate", "infer", "mosaic", "clip"))
    parser.add_argument("--model", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    models = cfg["models"]
    if args.model not in models:
        raise KeyError(f"Unknown model: {args.model}")
    model = models[args.model]
    run_dir = ROOT / model["run_dir"]
    artifact = run_dir / model["artifact"]
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    inference_dir = (ROOT / cfg["inference_root"] / args.model).resolve()
    config = str(model["config"])

    if args.stage == "evaluate":
        script = "src/experimental_tabular/evaluate_tabular_model.py" if model["family"] == "tabular" else "src/experimental_models/evaluate_model.py"
        command = [sys.executable, str(ROOT / script), "--config", config, "--run-dir", str(run_dir)]
    elif args.stage == "infer":
        script = "src/experimental_tabular/infer_full_tiles_tabular.py" if model["family"] == "tabular" else "src/experimental_models/infer_full_tiles.py"
        artifact_flag = "--model-file" if model["family"] == "tabular" else "--checkpoint"
        command = [sys.executable, str(ROOT / script), "--config", config, "--run-dir", str(run_dir), artifact_flag, str(model["artifact"]), "--output-dir-name", str(inference_dir)]
    elif args.stage == "mosaic":
        command = [sys.executable, str(ROOT / "src/experimental_models/mosaic_full_inference.py"), "--run-dir", str(run_dir), "--output-dir-name", str(inference_dir)]
    else:
        command = [sys.executable, str(ROOT / "src/experimental_models/clip_outputs_to_mt.py"), "--run-dir", str(run_dir), "--boundary", str(cfg["boundary"]), "--reference-area-ha", str(cfg["reference_area_ha"]), "--output-dir-name", str(inference_dir)]
    print(" ".join(command))
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
