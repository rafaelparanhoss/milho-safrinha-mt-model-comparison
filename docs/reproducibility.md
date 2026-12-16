# Reproduction guide

Run from a clean repository root. [Install dependencies](../README.md#getting-started) and check the [input tree](../inputs/README.md). Python 3.11.0 and the pinned packages reflect the local validation environment, not a lockfile of every historical run. The local PyTorch build was 2.11.0+cu128. Select a compatible build for your hardware. The plotting scripts use Times New Roman; provide a licensed local font for matching layouts. Do not run with Python optimisation enabled: several scientific checks use assertions.

**Without private inputs:** read the CSVs and previews, run `python -m unittest discover -s tests -v`, inspect CLI help and the public source. These tests cover table arithmetic, configuration and synthetic stripe boundaries, not an end-to-end run. The commands below are for users with the necessary inputs. Statewide processing requires substantial disk, memory and compute.

## 1. Inputs and references

Prefer the original substituted tiles. Otherwise prepare both sets described in [Input25](inputs.md), then:

```bash
python src/v3_direct/01_build_input25_subst.py --dry-run
python src/v3_direct/01_build_input25_subst.py
```

Check for exactly 169 aligned pairs. The grid test cannot establish band identity. Skip the first command below if the original split already exists. Skip the second if you have the 551-point layer. If you have the retained reference, skip the overlap and filtering steps as well. Do not reshuffle an existing split.

```bash
python src/v3_direct/02_split_samples.py --config configs/split.yaml
python revision_v2/src/01_subset_mt.py
python revision_v2/src/02_audit_external_overlap.py
python revision_v2/src/04_build_reference_v2.py
```

## 2. Labels and shards

```bash
python src/v3_direct/03_rasterize_labels.py --config configs/labels.yaml
python revision_v2/src/06_generate_patches_v2.py
python src/v3_direct/05_qc_shards.py --config revision_v2/experiment_v2/configs/patches_revision_v2_500m.yaml
```

Check `revision_v2/experiment_v2/manifests/` and `reports/` for 60 labelled tiles, the [sampling targets](models.md) and shard QC. Keep generated manifests on the same machine; some include local paths.

## 3. Train and map

The training wrapper plans by default; `--execute` starts training. This Bash loop runs each model separately. Stop on any failure. With other shells, run each Python command separately with a slug from the loop.

```bash
set -e
for model in random_forest xgboost unet2d unetpp deeplabv3plus fcn_vgg hrnet_lite; do
  python revision_v2/src/07_train_all_models_v2.py --model "$model" --execute
  for stage in evaluate infer mosaic clip; do
    python revision_v2/src/08_run_v2_posttraining.py --model "$model" --stage "$stage"
  done
done
python revision_v2/src/07_train_all_models_v2.py --status
```

Use a fresh output tree. The wrapper skips existing checkpoint files and can allocate another attempt following an interruption. The benchmark binds explicitly to `models/<slug>/attempt_001/` (joblib for trees, `checkpoint_best.pt` for networks); never mix attempts or cached outputs. Inference writes probabilities and binaries under `revision_v2/experiment_v2/inference/<slug>/`. Segmentation uses 256-pixel windows with default stride equal to patch size; overlapping predictions are averaged. Only `p >= 0.50` is mapped. Historical evaluator filenames containing “sweep” or “best_threshold” now refer to the single threshold. Use the primary test row in `metrics_by_split_threshold_0p50.csv`.

## 4. External, municipal and spatial evaluation

```bash
python revision_v2/src/09_external_validation_v2.py
python revision_v2/src/municipal_area_v2/02_inventory_probability_sources.py
python revision_v2/src/municipal_area_v2/03_compute_municipal_mapped_area.py
python revision_v2/src/municipal_area_v2/04_build_municipal_metrics.py
python revision_v2/src/12_verify_area_wape_provenance.py --stage statewide
python revision_v2/src/12_verify_area_wape_provenance.py --stage finish
python revision_v2/src/11_consolidate_results_v2.py
python revision_v2/scientific_enrichment/scripts/agreement.py
python revision_v2/scientific_enrichment/scripts/location.py
python revision_v2/finalization/scripts/01_fragmentation.py
```

Stage 12 intentionally precedes 11. It checks sources, map areas, sampled probability linkage and municipal metrics before consolidation. Local outputs go under `revision_v2/`, not the curated [results](../results/). Keep the same paths between stages. Agreement caches stripes; never reuse a populated workspace with different maps.

## 5. Optional renderers

```bash
python revision_v2/IJRS_scientific_revision/03_figures/scripts/map_panels.py
python revision_v2/IJRS_scientific_revision/03_figures/scripts/make_figures.py
python revision_v2/IJRS_scientific_revision/03_figures/scripts/final_layout_figures.py
```

These render municipal and state panels, gross/net disagreement, agreement and fragmentation from locally computed products. With the [additional private display inputs](../inputs/README.md), `inference_panel.py` and `local_panels.py` in that same directory render the workflow and local examples. Layouts requiring QGIS or manual assembly are not rebuilt. Scripts do not replace the archived PNGs. Keep outputs showing reference data private.
