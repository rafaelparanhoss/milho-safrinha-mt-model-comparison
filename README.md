# Milho Safrinha MT - Model Comparison

This repository presents an experimental comparison of supervised machine
learning and deep learning models for second-crop maize mapping in Mato Grosso,
Brazil, using a 25-channel multisensor satellite input stack.

![Model comparison - validation](figures/model_comparison_primary_val.png)

The comparison uses a final Input25 stack, corrected reference samples, common
training shards, and common validation/test splits. The main mapped product is
the model prediction clipped to the Mato Grosso boundary, without applying an
agricultural mask. The C10 agricultural mask is kept only as a complementary
diagnostic analysis.

This is a technical and reproducible modeling experiment. It is not an official
governmental crop map.

## Test-Set Summary

The same threshold-selection criterion can also be inspected on the primary
test split.

![Model comparison - test](figures/model_comparison_primary_test.png)

## Spatial Examples

The panels below show qualitative examples of the model outputs over selected
agricultural landscapes. Colors identify model predictions consistently across
the panels.


![Spatial model outputs - example 01](figures/model_outputs_examples_01.png)

![Spatial model outputs - example 02](figures/model_outputs_examples_02.png)

## Study Scope

- Area of interest: Mato Grosso, Brazil
- Crop: second-crop maize ("milho safrinha")
- Reference year: 2023
- Input: 25-channel multisensor satellite stack
- Aggregate area reference: IBGE/PAM 2023
- Main area product: Mato Grosso clipped full map, no agricultural mask
- Complementary product: C10-constrained diagnostic map

## Input25 Stack

Input25 is a multisensor stack derived from:

- Landsat 8/9 optical data
- Sentinel-2 optical data
- Sentinel-1 SAR data
- optical valid-count layers

The raster tiles, reference samples, C10 mask, training shards, checkpoints,
probability tiles, and statewide mosaics are external artifacts and are not
included in this public repository.

## Models Compared

- U-Net 2D
- U-Net++
- DeepLabV3+
- HRNet-lite
- FCN/VGG-like
- Random Forest
- XGBoost

The comparison uses common thresholds (`0.25`, `0.50`, and `0.70`). For each
model, the selected threshold is the one whose Mato Grosso clipped area is
closest to the IBGE/PAM aggregate reference. Validation and test metrics are
reported at that selected threshold.

## Repository Structure

```text
configs/   Public final model configs and path templates
docs/      Data-source, model-comparison, and reproducibility notes
figures/   Lightweight comparison cards and spatial examples
src/       Training, evaluation, inference, and postprocessing scripts
```

## Quick Start

Prepare the external artifacts described in `configs/paths.example.yaml`, then
run a model with one of the public final configs.

Deep-learning example:

```bash
python src/training/train_deep_model.py --config configs/hrnet_lite_final.yaml --paths configs/paths.example.yaml --run-name hrnet_lite_final_run1
python src/evaluation/evaluate_deep_model.py --config configs/hrnet_lite_final.yaml --paths configs/paths.example.yaml --run-dir outputs/runs/hrnet_lite_final_run1
python src/inference/infer_full_tiles_deep.py --config configs/hrnet_lite_final.yaml --paths configs/paths.example.yaml --run-dir outputs/runs/hrnet_lite_final_run1
python src/inference/binarize_probability_tiles.py --run-dir outputs/runs/hrnet_lite_final_run1 --thresholds 0.25 0.50 0.70
python src/postprocessing/mosaic_full_inference.py --run-dir outputs/runs/hrnet_lite_final_run1
python src/postprocessing/apply_c10_mask.py --paths configs/paths.example.yaml --run-dir outputs/runs/hrnet_lite_final_run1
```

Tabular example:

```bash
python src/training/train_tabular_model.py --config configs/random_forest_final.yaml --paths configs/paths.example.yaml --run-name random_forest_final_run1
python src/evaluation/evaluate_tabular_model.py --config configs/random_forest_final.yaml --paths configs/paths.example.yaml --run-dir outputs/runs/random_forest_final_run1
python src/inference/infer_full_tiles_tabular.py --config configs/random_forest_final.yaml --paths configs/paths.example.yaml --run-dir outputs/runs/random_forest_final_run1
```

## External Artifacts

The repository intentionally excludes heavy or private artifacts:

- Input25 GeoTIFF tiles
- reference sample geometries
- C10 mask rasters
- training shards
- trained checkpoints
- full inference outputs
- statewide mosaics

Use `configs/paths.example.yaml` as a template for local paths.

## Documentation

- [Data sources](docs/data_sources.md)
- [Model comparison](docs/model_comparison.md)
- [Repository structure](docs/repository_structure.md)
- [Reproducibility](docs/reproducibility.md)

## Notes on Interpretation

IBGE/PAM is used only as an aggregate area reference for threshold comparison.
It is not pixel-level validation. Model quality should be interpreted together
with validation/test metrics and spatial inspection.
