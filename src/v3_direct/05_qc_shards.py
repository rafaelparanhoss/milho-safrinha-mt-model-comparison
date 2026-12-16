from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit all generated direct Input25 shards.")
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    shards_dir = root / config["shards_dir"]
    ignore_value = int(config["ignore_value"])
    allowed_values = {0, 1, ignore_value}
    rows = []

    for split in ("train", "test", "val"):
        for path in sorted((shards_dir / split).glob("*.npz")):
            row = {"split": split, "path": str(path), "size_bytes": path.stat().st_size, "status": "ok"}
            try:
                with np.load(path, allow_pickle=False) as data:
                    x = data["X"]
                    y = data["Y"]
                values, counts = np.unique(y, return_counts=True)
                unique = {int(value): int(count) for value, count in zip(values, counts)}
                row.update(
                    {
                        "patches": int(x.shape[0]),
                        "x_shape": str(tuple(x.shape)),
                        "y_shape": str(tuple(y.shape)),
                        "x_dtype": str(x.dtype),
                        "y_dtype": str(y.dtype),
                        "x_min": float(x.min()),
                        "x_max": float(x.max()),
                        "y_values": "|".join(str(value) for value in sorted(unique)),
                        "pixels_0": unique.get(0, 0),
                        "pixels_1": unique.get(1, 0),
                        "pixels_255": unique.get(ignore_value, 0),
                    }
                )
                problems = []
                if x.ndim != 4 or x.shape[1:] != (int(config["patch_size"]), int(config["patch_size"]), int(config["input_channels"])):
                    problems.append("unexpected X shape")
                if y.shape != x.shape[:3]:
                    problems.append("X/Y shape mismatch")
                if x.dtype != np.float32 or y.dtype != np.uint8:
                    problems.append("unexpected dtype")
                if not np.isfinite(x).all() or float(x.min()) < 0.0 or float(x.max()) > 1.0:
                    problems.append("invalid X range or NaN")
                if not set(unique).issubset(allowed_values):
                    problems.append("unexpected Y values")
                if problems:
                    row["status"] = "; ".join(problems)
            except Exception as exc:
                row["status"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)

    frame = pd.DataFrame(rows)
    by_file_path = root / config["shard_qc_by_file_report"]
    summary_path = root / config["shard_qc_summary_report"]
    by_file_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(by_file_path, index=False)

    ok = frame["status"].eq("ok")
    summary = {
        "status": "PASS" if bool(ok.all()) and len(frame) else "FAIL",
        "shards_total": len(frame),
        "shards_ok": int(ok.sum()),
        "shards_failed": int((~ok).sum()),
        "by_split": {
            split: {
                "shards": int(len(group)),
                "patches": int(group["patches"].sum()),
                "size_bytes": int(group["size_bytes"].sum()),
                "pixels_0": int(group["pixels_0"].sum()),
                "pixels_1": int(group["pixels_1"].sum()),
                "pixels_255": int(group["pixels_255"].sum()),
                "x_min": float(group["x_min"].min()),
                "x_max": float(group["x_max"].max()),
            }
            for split, group in frame[ok].groupby("split")
        },
        "failed_files": frame.loc[~ok, ["path", "status"]].to_dict("records"),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
