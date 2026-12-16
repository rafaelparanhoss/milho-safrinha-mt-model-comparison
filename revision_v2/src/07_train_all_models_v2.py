from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
V2_ROOT = ROOT / "revision_v2" / "experiment_v2"
MODELS = (
    ("random_forest", "src/experimental_tabular/train_tabular_model.py", "random_forest_revision_v2.yaml", "model.joblib", 42),
    ("xgboost", "src/experimental_tabular/train_tabular_model.py", "xgboost_revision_v2.yaml", "model.joblib", 42),
    ("unet2d", "src/experimental_models/train_model.py", "unet2d_revision_v2.yaml", "checkpoint_best.pt", 42),
    ("unetpp", "src/experimental_models/train_model.py", "unetpp_revision_v2.yaml", "checkpoint_best.pt", 42),
    ("deeplabv3plus", "src/experimental_models/train_model.py", "deeplabv3plus_revision_v2.yaml", "checkpoint_best.pt", 42),
    ("fcn_vgg", "src/experimental_models/train_model.py", "fcn_vgg_revision_v2.yaml", "checkpoint_best.pt", 42),
    ("hrnet_lite", "src/experimental_models/train_model.py", "hrnet_lite_revision_v2.yaml", "checkpoint_best.pt", 42),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sequential, restart-safe Revision V2 training runner.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true", help="Actually launch training.")
    action.add_argument("--status", action="store_true", help="Report completed/incomplete V2 model attempts without training.")
    parser.add_argument("--model", action="append", choices=[item[0] for item in MODELS], help="Train only named model(s), in canonical order.")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def completed_attempt(model_root: Path, checkpoint_name: str) -> Path | None:
    attempts = sorted(model_root.glob("attempt_*"))
    for attempt in reversed(attempts):
        if (attempt / checkpoint_name).is_file():
            return attempt
    return None


def next_attempt(model_root: Path) -> Path:
    indexes = [int(path.name.rsplit("_", 1)[-1]) for path in model_root.glob("attempt_*") if path.name.rsplit("_", 1)[-1].isdigit()]
    return model_root / f"attempt_{max(indexes, default=0) + 1:03d}"


def status_rows(selected: list[tuple[str, str, str, str, int]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for model, _, config_name, checkpoint_name, seed in selected:
        model_root = V2_ROOT / "models" / model
        complete_dir = completed_attempt(model_root, checkpoint_name)
        next_dir = next_attempt(model_root)
        model_dir = complete_dir or next_dir
        rows.append(
            {
                "model": model,
                "config": str((V2_ROOT / "configs" / "models" / config_name).relative_to(ROOT)),
                "seed": str(seed),
                "status": "complete" if complete_dir is not None else "not_complete",
                "checkpoint": str((model_dir / checkpoint_name).relative_to(ROOT)),
                "next_attempt": str(next_dir.relative_to(ROOT)),
            }
        )
    return rows


def main() -> int:
    args = parse_args()
    logs = V2_ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    selected = [item for item in MODELS if not args.model or item[0] in args.model]
    if args.status:
        print(json.dumps(status_rows(selected), indent=2))
        return 0
    status_path = logs / "training_runner_status.json"
    rows: list[dict[str, str]] = []

    for model, script_rel, config_name, checkpoint_name, seed in selected:
        model_root = V2_ROOT / "models" / model
        config = V2_ROOT / "configs" / "models" / config_name
        complete_dir = completed_attempt(model_root, checkpoint_name)
        model_dir = complete_dir or next_attempt(model_root)
        checkpoint = model_dir / checkpoint_name
        stdout_log = logs / f"{model}_train.stdout.log"
        row = {
            "model": model,
            "config": str(config.relative_to(ROOT)),
            "seed": str(seed),
            "output_dir": str(model_dir.relative_to(ROOT)),
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "status": "planned",
            "started_utc": "",
            "ended_utc": "",
            "failure_reason": "",
        }
        if complete_dir is not None:
            row["status"] = "already_complete_skipped"
        elif args.execute:
            row["started_utc"] = utc_now()
            run_name = str(model_dir.resolve())
            command = [sys.executable, str(ROOT / script_rel), "--config", str(config.relative_to(ROOT)), "--run-name", run_name]
            with stdout_log.open("a", encoding="utf-8") as stdout:
                process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                assert process.stdout is not None
                for line in process.stdout:
                    print(line, end="")
                    stdout.write(line)
                result_code = process.wait()
            row["ended_utc"] = utc_now()
            if result_code == 0 and checkpoint.is_file():
                row["status"] = "complete"
            else:
                row["status"] = "failed"
                row["failure_reason"] = f"returncode={result_code}; see {stdout_log.relative_to(ROOT)}"
        rows.append(row)
        status_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        if row["status"] == "failed":
            break

    with (logs / "training_runner_status.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))
    return 0 if all(row["status"] != "failed" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
