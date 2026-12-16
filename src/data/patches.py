from __future__ import annotations

from src.utils.files import ROOT, load_yaml

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window


SPLIT_BANDS = {"train": 1, "test": 2, "val": 3}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build spatially balanced direct Input25 training shards.")
    parser.add_argument("--config", default="configs/patches.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def round_robin_select(
    candidates_by_tile: dict[str, list[dict]],
    target: int,
    rng: random.Random,
) -> list[dict]:
    queues = {tile: list(items) for tile, items in candidates_by_tile.items() if items}
    for items in queues.values():
        rng.shuffle(items)
    tile_order = list(queues)
    rng.shuffle(tile_order)
    selected: list[dict] = []
    while tile_order and len(selected) < target:
        next_round = []
        for tile in tile_order:
            if queues[tile] and len(selected) < target:
                selected.append(queues[tile].pop())
            if queues[tile]:
                next_round.append(tile)
        tile_order = next_round
    return selected


def concentration_stats(selected: list[dict], eligible_tiles: set[str]) -> dict:
    counts = pd.Series([item["tile_id"] for item in selected], dtype="object").value_counts()
    values = counts.to_numpy(dtype=float)
    return {
        "tiles_eligible": len(eligible_tiles),
        "tiles_used": int(len(counts)),
        "tiles_ignored": int(len(eligible_tiles - set(counts.index))),
        "ignored_tile_ids": sorted(eligible_tiles - set(counts.index)),
        "patches_per_used_tile_min": int(values.min()) if len(values) else 0,
        "patches_per_used_tile_mean": float(values.mean()) if len(values) else 0.0,
        "patches_per_used_tile_median": float(np.median(values)) if len(values) else 0.0,
        "patches_per_used_tile_max": int(values.max()) if len(values) else 0,
        "largest_tile_fraction": float(values.max() / values.sum()) if len(values) else 0.0,
    }


def collect_candidates(
    records: list[dict],
    split: str,
    band: int,
    config: dict,
    rng: random.Random,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]], list[dict], int, int, int]:
    patch_size = int(config["patch_size"])
    ignore_value = int(config["ignore_value"])
    min_pos = int(config["min_pos_pixels"])
    min_neg = int(config["min_neg_pixels"])
    max_tries = int(config["max_tries_per_tile"])
    target = int(config["patch_targets"][split])
    candidate_factor = float(config.get("candidate_factor_per_tile", 3.0))
    candidate_floor = int(config.get("candidate_floor_per_tile_per_class", 32))
    per_tile_cap = max(candidate_floor, math.ceil(target / max(len(records), 1) * candidate_factor))

    positive: dict[str, list[dict]] = defaultdict(list)
    negative: dict[str, list[dict]] = defaultdict(list)
    tile_rows: list[dict] = []
    attempts_total = 0
    mixed_total = 0
    cap_rejected_total = 0

    for record in records:
        tile = str(record["tile_id"])
        seen_windows: set[tuple[int, int]] = set()
        attempts = mixed = duplicates = cap_rejected = 0
        with rasterio.open(record["gt_path"]) as gt:
            label = gt.read(band)
            max_row, max_col = gt.height - patch_size, gt.width - patch_size
            if min(max_row, max_col) >= 0:
                for _ in range(max_tries):
                    attempts += 1
                    attempts_total += 1
                    row, col = rng.randint(0, max_row), rng.randint(0, max_col)
                    if (row, col) in seen_windows:
                        duplicates += 1
                        continue
                    seen_windows.add((row, col))
                    patch = label[row : row + patch_size, col : col + patch_size]
                    n_pos = int((patch == 1).sum())
                    n_neg = int((patch == 0).sum())
                    item = {
                        **record,
                        "split": split,
                        "band": band,
                        "row": row,
                        "col": col,
                        "n_pos": n_pos,
                        "n_neg": n_neg,
                        "n_ignore": int((patch == ignore_value).sum()),
                    }
                    if n_pos >= min_pos:
                        if len(positive[tile]) < per_tile_cap:
                            item["patch_type"] = "positive"
                            positive[tile].append(item)
                        else:
                            cap_rejected += 1
                            cap_rejected_total += 1
                    elif n_neg >= min_neg and n_pos < min_pos:
                        if len(negative[tile]) < per_tile_cap:
                            item["patch_type"] = "negative"
                            negative[tile].append(item)
                        else:
                            cap_rejected += 1
                            cap_rejected_total += 1
                    else:
                        mixed += 1
                        mixed_total += 1
                    if len(positive[tile]) >= per_tile_cap and len(negative[tile]) >= per_tile_cap:
                        break
        tile_rows.append(
            {
                "split": split,
                "tile_id": tile,
                "eligible": True,
                "attempts": attempts,
                "duplicate_windows_rejected": duplicates,
                "mixed_rejected": mixed,
                "candidate_cap_rejected": cap_rejected,
                "positive_candidates": len(positive[tile]),
                "negative_candidates": len(negative[tile]),
                "candidate_cap_per_class": per_tile_cap,
            }
        )
    return positive, negative, tile_rows, attempts_total, mixed_total, cap_rejected_total


def write_summary(path: Path, dry_run: bool, config: dict, stats: dict, tile_report: pd.DataFrame) -> None:
    lines = [
        "# Round-robin Input25 shard summary",
        "",
        f"- Dry run: **{dry_run}**",
        f"- Sampling strategy: **{config.get('sampling_strategy', 'round_robin_tiles')}**",
        f"- Patch size: **{config['patch_size']}**",
        f"- Input channels: **{config['input_channels']}**",
        f"- Scale divisor: **{config['scale_u16']}**",
        "",
        "## Split summary",
        "",
        "```json",
        json.dumps(stats, indent=2),
        "```",
        "",
        "## Per-tile concentration",
        "",
        "```text",
        tile_report.to_string(index=False),
        "```",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    args = parse_args(argv)
    root = ROOT
    config = load_yaml(root / args.config)
    strategy = str(config.get("sampling_strategy", "round_robin_tiles"))
    if strategy != "round_robin_tiles":
        raise ValueError(f"Unsupported sampling_strategy: {strategy}")

    label_manifest_dir = root / config.get("label_manifest_dir", config["manifest_dir"])
    output_manifest_dir = root / config["manifest_dir"]
    manifest = pd.read_csv(label_manifest_dir / "gt_rasterization_manifest.csv")
    eligible = manifest.loc[manifest["n_samples"].gt(0)].copy()
    missing_inputs = [Path(value) for value in eligible["input_path"] if not Path(value).exists()]
    if missing_inputs:
        raise FileNotFoundError(
            f"Patch generation requires the original 25-channel Input25 TIFFs. "
            f"Missing {len(missing_inputs)} source tiles; example: {missing_inputs[0]}"
        )
    missing = [path for path in manifest.loc[manifest["status"].ne("no_samples"), "gt_path"] if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} label rasters. Labels must exist before shard generation.")

    shards_dir = root / config["shards_dir"]
    rng = random.Random(int(config["seed"]))
    selected: dict[str, list[dict]] = {}
    stats: dict[str, dict] = {}
    tile_report_rows: list[dict] = []

    for split, band in SPLIT_BANDS.items():
        eligible_frame = manifest[manifest[f"n_{split}"].gt(0)].copy()
        records = eligible_frame.to_dict("records")
        eligible_tiles = set(eligible_frame["tile_id"].astype(str))
        positive, negative, candidate_rows, attempts, mixed, cap_rejected = collect_candidates(records, split, band, config, rng)
        positive_target = round(int(config["patch_targets"][split]) * float(config.get("positive_fraction", 0.5)))
        negative_target = int(config["patch_targets"][split]) - positive_target
        selected_positive = round_robin_select(positive, positive_target, rng)
        selected_negative = round_robin_select(negative, negative_target, rng)
        selected[split] = selected_positive + selected_negative
        rng.shuffle(selected[split])

        selected_by_tile_type = (
            pd.DataFrame(selected[split]).groupby(["tile_id", "patch_type"]).size().unstack(fill_value=0)
            if selected[split]
            else pd.DataFrame()
        )
        for row in candidate_rows:
            tile = row["tile_id"]
            row["selected_positive"] = int(selected_by_tile_type.loc[tile, "positive"]) if tile in selected_by_tile_type.index and "positive" in selected_by_tile_type.columns else 0
            row["selected_negative"] = int(selected_by_tile_type.loc[tile, "negative"]) if tile in selected_by_tile_type.index and "negative" in selected_by_tile_type.columns else 0
            row["selected_total"] = row["selected_positive"] + row["selected_negative"]
            row["used"] = row["selected_total"] > 0
            if row["used"]:
                row["unused_reason"] = ""
            elif row["positive_candidates"] + row["negative_candidates"] == 0:
                row["unused_reason"] = "no_valid_candidates"
            else:
                row["unused_reason"] = "round_robin_target_filled"
            tile_report_rows.append(row)

        concentration = concentration_stats(selected[split], eligible_tiles)
        desired_tiles = int(config.get("minimum_tiles_used", {}).get(split, 0))
        stats[split] = {
            "target": int(config["patch_targets"][split]),
            "selected": len(selected[split]),
            "positive_target": positive_target,
            "negative_target": negative_target,
            "selected_positive": len(selected_positive),
            "selected_negative": len(selected_negative),
            "positive_candidates": sum(len(items) for items in positive.values()),
            "negative_candidates": sum(len(items) for items in negative.values()),
            "tiles_with_positive_candidates": sum(bool(items) for items in positive.values()),
            "tiles_with_negative_candidates": sum(bool(items) for items in negative.values()),
            "mixed_rejected": mixed,
            "candidate_cap_rejected": cap_rejected,
            "attempts": attempts,
            "target_reached": len(selected[split]) == int(config["patch_targets"][split]),
            "expected_shards": math.ceil(len(selected[split]) / int(config["shard_size"])),
            "minimum_tiles_used_acceptance": desired_tiles,
            **concentration,
        }
        stats[split]["spatial_coverage_accepted"] = concentration["tiles_used"] >= desired_tiles

    inventory = pd.DataFrame([item for items in selected.values() for item in items])
    tile_report = pd.DataFrame(tile_report_rows).sort_values(["split", "tile_id"])
    inventory_path = root / config["shard_inventory_report"]
    tile_report_path = root / config["shard_tile_report"]
    summary_path = root / config["shard_summary_report"]
    for path in (inventory_path, tile_report_path, summary_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(inventory_path, index=False)
    tile_report.to_csv(tile_report_path, index=False)
    write_summary(summary_path, args.dry_run, config, stats, tile_report)
    print(json.dumps(stats, indent=2))
    if args.dry_run:
        accepted = all(item["target_reached"] and item["spatial_coverage_accepted"] for item in stats.values())
        return 0 if accepted else 2

    existing = list(shards_dir.rglob("*.npz")) if shards_dir.exists() else []
    if existing and not args.overwrite:
        raise FileExistsError(f"Shards already exist; pass --overwrite to replace only this experiment: {shards_dir}")
    if args.overwrite:
        for path in existing:
            path.unlink()

    output_manifest_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, items in selected.items():
        split_dir = shards_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(items), int(config["shard_size"])):
            part, xs, ys = items[start : start + int(config["shard_size"])], [], []
            for item in part:
                window = Window(item["col"], item["row"], int(config["patch_size"]), int(config["patch_size"]))
                with rasterio.open(item["input_path"]) as src:
                    xs.append(src.read(window=window).transpose(1, 2, 0).astype("float32") / float(config["scale_u16"]))
                with rasterio.open(item["gt_path"]) as gt:
                    ys.append(gt.read(item["band"], window=window).astype("uint8"))
            shard = split_dir / f"{split}_shard_{start // int(config['shard_size']):04d}.npz"
            np.savez_compressed(shard, X=np.stack(xs), Y=np.stack(ys))
            rows.extend({**item, "shard_file": str(shard)} for item in part)
    pd.DataFrame(rows).to_csv(output_manifest_dir / "patch_manifest.csv", index=False)
    for split in SPLIT_BANDS:
        files = list((shards_dir / split).glob("*.npz"))
        stats[split]["generated_shards"] = len(files)
        stats[split]["generated_size_bytes"] = sum(path.stat().st_size for path in files)
        stats[split]["generated_size_gb"] = stats[split]["generated_size_bytes"] / (1024**3)
    (output_manifest_dir / "shards_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_summary(summary_path, False, config, stats, tile_report)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
