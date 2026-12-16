"""Small release checks; no model construction or private files."""
import csv
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / "revision_v2"
CFG = V / "experiment_v2/configs"


def config(path):
    return yaml.safe_load(path.read_text(encoding="utf8"))


def rows(name):
    with (ROOT / "results" / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class Benchmark(unittest.TestCase):
    def test_runners(self):
        runner = runpy.run_path(str(V / "src/07_train_all_models_v2.py"))
        inf = config(CFG / "inference_v2.yaml")
        self.assertEqual(inf["threshold"], 0.5)
        self.assertEqual(len(inf["models"]), 7)
        self.assertEqual({x[0] for x in runner["MODELS"]}, set(inf["models"]))
        for slug, trainer, filename, artifact, seed in runner["MODELS"]:
            info = inf["models"][slug]
            self.assertTrue((ROOT / trainer).is_file())
            self.assertEqual(ROOT / info["config"], CFG / "models" / filename)
            self.assertEqual(info["artifact"], artifact)
            self.assertEqual(ROOT / info["run_dir"], CFG.parent / "models" / slug / "attempt_001")
            d = config(ROOT / info["config"])
            self.assertEqual((d["seed"], seed), (42, 42))
            self.assertEqual(d["thresholds"], [0.5])
            self.assertEqual(d.get("train", {}).get("threshold", 0.5), 0.5)
            self.assertEqual((d["input_channels"], d["patch_size"], d["ignore_value"]), (25, 256, 255))
            for name, split in (("train", "train"), ("primary_val", "val"), ("primary_test", "test")):
                self.assertEqual(ROOT / d["data"][name + "_sources"][0]["path"], CFG.parent / "shards" / split)

    def test_preparation(self):
        patch_cfg = config(CFG / "patches_revision_v2_500m.yaml")
        labels = config(ROOT / "configs/labels.yaml")
        self.assertEqual(patch_cfg["label_manifest_dir"], labels["manifest_dir"])
        self.assertEqual(patch_cfg["patch_targets"], {"train": 6000, "val": 1200, "test": 1200})
        self.assertEqual(patch_cfg["positive_fraction"], 0.5)
        self.assertFalse(labels["rasterize"]["all_touched"])
        self.assertEqual(labels["ignore_value"], 255)

    def test_provenance_guards(self):
        common = runpy.run_path(str(V / "src/municipal_area_v2/common.py"))
        self.assertEqual(common["repo_root"](), ROOT)
        self.assertEqual(len(common["threshold_audit_models"](ROOT)), 7)
        self.assertEqual(set(common["scenario_thresholds"](ROOT)), {"A_fixed_0p50"})
        for path in ("outputs/runs/old/probability", "data/other.csv", "revision_v2/audit/other"):
            with self.assertRaises(ValueError):
                common["require_v2_result"](ROOT, ROOT / path)
        with patch.dict(common["scenario_thresholds"].__globals__, load_yaml=lambda _: {"scenarios": {}}):
            with self.assertRaises(ValueError):
                common["scenario_thresholds"](ROOT)

    def test_summary(self):
        models = {r["model"]: r for r in rows("model_results_v2")}
        self.assertEqual(len(models), 7)
        municipal = rows("municipal_long")
        self.assertEqual(len(municipal), 987)
        for name, record in models.items():
            self.assertEqual(int(record["external_detected"]) + int(record["external_omitted"]), 551)
            self.assertAlmostEqual(int(record["external_detected"]) / 551, float(record["external_recall"]))
            group = [x for x in municipal if x["model"] == name]
            self.assertEqual(len({r["municipality_name"] for r in group}), 141)
            paired = [r for r in group if r["pam_value_status"] in ("valid_positive", "valid_zero")]
            self.assertEqual(len(paired), 123)
            error = sum(abs(float(x["mapped_area_ha"]) - float(x["pam_planted_area_ha"])) for x in paired)
            self.assertAlmostEqual(100 * error / sum(float(x["pam_planted_area_ha"]) for x in paired),
                                   float(record["municipal_WAPE"]))
        fragments = rows("fragmentation_metrics_v2")
        self.assertEqual(len(fragments), 7)
        for r in fragments:
            self.assertEqual((float(r["threshold"]), int(r["connectivity"])), (0.5, 8))
            self.assertAlmostEqual(float(r["mapped_area_ha"]), float(models[r["model"]]["mapped_area_ha"]), places=4)

    def test_agreement_tables(self):
        matrix = {r[""]: r for r in rows("jaccard_matrix")}
        self.assertEqual(len(matrix), 7)
        pairs = rows("pairs")
        self.assertEqual(len(pairs), 21)
        for r in pairs:
            a, b = r["model_A"], r["model_B"]
            self.assertAlmostEqual(float(matrix[a][b]), float(matrix[b][a]))
            self.assertAlmostEqual(float(matrix[a][b]), float(r["intersection_ha"]) / float(r["union_ha"]))
        votes = rows("votes")
        self.assertEqual([int(x["votes"]) for x in votes], list(range(8)))
        self.assertAlmostEqual(sum(float(x["pct_union"]) for x in votes[1:]), 100)
        pair = next(x for x in pairs if x["model_A"] == "U-Net 2D" and x["model_B"] == "HRNet Lite")
        location = rows("unet_hrnet_location")
        self.assertAlmostEqual(sum(float(x["disagree"]) for x in location), float(pair["disagree_ha"]))
        for r in location:
            self.assertAlmostEqual(float(r["within_municipality_offset"]),
                                   float(r["disagree"]) - abs(float(r["net_unet_minus_hrnet"])))

    def test_synthetic_stripes(self):
        script = runpy.run_path(str(V / "finalization/scripts/01_fragmentation.py"))
        self.assertEqual(script["tests"](), 35)


if __name__ == "__main__":
    unittest.main()
