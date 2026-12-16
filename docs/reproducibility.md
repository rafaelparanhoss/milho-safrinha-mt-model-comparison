# Reproduction guide

Run from a clean repository root. [Install dependencies](../README.md#getting-started) and check the [input tree](../inputs/README.md). Python 3.11.0 and the pinned packages reflect the local validation environment, not a lockfile of every historical run. The local PyTorch build was 2.11.0+cu128. Select a compatible build for your hardware. The plotting scripts use Times New Roman; provide a licensed local font for matching layouts. Do not run with Python optimisation enabled: several scientific checks use assertions.

**Without private inputs:** read the CSVs and previews, run `python -m unittest discover -s tests -v`, inspect CLI help and the public source. These tests cover table arithmetic, configuration and synthetic stripe boundaries, not an end-to-end run. The commands below are for users with the necessary inputs. Statewide processing requires substantial disk, memory and compute.

## Environment

Run the modules from the repository root. If a separate PostGIS installation sets incompatible PROJ or GDAL variables, use a fresh PowerShell session with the virtual environment active and clear only these process-local overrides before running Python:

```powershell
$env:PROJ_LIB = $null
$env:PROJ_DATA = $null
$env:GDAL_DATA = $null
```

## 1. Inputs and references

Prefer the original substituted tiles. Otherwise prepare both sets described in [Input25](inputs.md), then:

```bash
python -m src.data.input25 --dry-run
python -m src.data.input25
```

Check for exactly 169 aligned pairs. The grid test cannot establish band identity. For a fresh reference preparation from the original polygons and external points:

```bash
python -m src.data.prepare references
```

This runs `split`, `points`, `proximity` and `filter` in order. Run a single step with e.g. `python -m src.data.prepare proximity`. Skip `split` if an original split already exists. Skip `points` if you already have the 551-point layer. With both the retained reference and the external subset, skip this group. Never reshuffle an existing split. The split module accepts a custom configuration via `python -m src.data.split --config configs/split.yaml`.

## 2. Labels and shards

```bash
python -m src.data.prepare samples
```

This runs `labels`, `patches` and `quality` in that order. Each accepts a custom YAML independently, e.g. `python -m src.data.labels --config configs/labels.yaml` or `python -m src.data.patches --config configs/patches.yaml`. Check `outputs/benchmark/manifests/` and `reports/` for 60 labelled tiles, the [sampling targets](models.md) and shard QC. Keep generated manifests on the same machine; some include local paths.

## 3. Train and map

The training wrapper plans by default; `--execute` starts training. This Bash loop runs each model separately. Stop on any failure. With other shells, run each Python command separately with a slug from the loop.

```bash
set -e
for model in random_forest xgboost unet2d unetpp deeplabv3plus fcn_vgg hrnet_lite; do
  python -m src.training.train_models --model "$model" --execute
  python -m src.inference.run --model "$model" --stage evaluate
  python -m src.inference.run --model "$model" --stage map
done
python -m src.training.train_models --status
```

`map` runs `infer`, `mosaic` and `clip`; each can also be selected independently with `--stage`. Use a fresh output tree under `outputs/benchmark/`. The wrapper skips existing checkpoint files and can allocate another attempt following an interruption. The benchmark binds explicitly to `models/<slug>/attempt_001/` (joblib for trees, `checkpoint_best.pt` for networks); never mix attempts or cached outputs. Inference writes probabilities and binaries under `outputs/benchmark/inference/<slug>/`. Segmentation uses 256-pixel windows with default stride equal to patch size; overlapping predictions are averaged. Only `p >= 0.50` is mapped. Historical evaluator filenames containing “sweep” or “best_threshold” now refer to the single threshold. Use the primary test row in `metrics_by_split_threshold_0p50.csv`.

## 4. External, municipal and spatial evaluation

```bash
python -m src.evaluation.external_detection
python -m src.evaluation.municipal
python -m src.evaluation.summary
python -m src.spatial_analysis.run
```

Municipal processing accepts `--stage inventory`, `area` or `metrics`. Summary checks statewide provenance, sampled probability linkage and municipal metrics before consolidating the seven runs. Local results go under `outputs/benchmark/results/`, `outputs/checks/` and `outputs/spatial/`, never the curated [results](../results/). Use a clean output tree for changed maps.

### Starting with classified maps

For analyses without checkpoints or training, place the seven state-clipped binary maps in a directory such as `data/maps/`. Name them `unet2d.tif`, `unetpp.tif`, `deeplabv3plus.tif`, `fcn_vgg.tif`, `hrnet_lite.tif`, `random_forest.tif` and `xgboost.tif`. Supply the threshold-0.50 maps without a crop mask, on a common EPSG:4326 grid with UInt8 classes 0/1 and nodata 255. The source threshold cannot be verified from a binary raster.

```bash
python -m src.evaluation.external_detection --maps-dir data/maps
python -m src.spatial_analysis.run --maps-dir data/maps
```

Standalone results stay in `outputs/standalone/`. Detection requires the 551-point layer. Spatial `--stage fragmentation` needs only the maps; `--stage agreement` also requires the 2023 municipal boundaries and includes the location breakdown. Use `--stage location` to repeat only that reduction from existing municipal patterns. Municipal WAPE still requires the original probability tiles. Standalone products do not certify benchmark provenance.

## 5. Optional renderers

```bash
python -m src.plotting.map_panels
python -m src.plotting.location
python -m src.plotting.agreement
```

These render municipal and state panels, gross/net disagreement, agreement and fragmentation from locally computed products. With the [additional private display inputs](../inputs/README.md), `python -m src.plotting.inference_panel` and `python -m src.plotting.local_panels` render the workflow and local examples. Layouts requiring QGIS or manual assembly are not rebuilt. Scripts write to `outputs/figures/` and do not replace the archived PNGs. Keep outputs showing reference data private.
