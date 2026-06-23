# Repository Structure

```text
repo_staging_model_comparison/
  README.md
  LICENSE
  requirements.txt
  configs/
    paths.example.yaml
    model_comparison.example.yaml
    unet2d_final.yaml
    unetpp_final.yaml
    deeplabv3plus_final.yaml
    fcn_vgg_final.yaml
    hrnet_lite_final.yaml
    random_forest_final.yaml
    xgboost_final.yaml
  docs/
    data_sources.md
    model_comparison.md
    repository_structure.md
    reproducibility.md
  figures/
    model_comparison_primary_val.png
    model_comparison_primary_test.png
    model_outputs_examples_01.png
    model_outputs_examples_02.png
  src/
    data/
    evaluation/
    inference/
    models/
    postprocessing/
    training/
    common.py
```

## What Is Included

- public source code for the comparison pipeline
- public final model configuration examples
- documentation for external artifacts and interpretation
- lightweight comparison figures

## What Is Not Included

- Input25 raster tiles
- real sample geometries
- C10 raster tiles
- training shards
- checkpoints
- probability tiles
- statewide mosaics
- local laboratory maintenance or audit files

Generated outputs are expected under `outputs/`, which is ignored by Git.
