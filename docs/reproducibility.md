# Reproducibility

This repository documents the model-comparison workflow and provides public
configuration templates. It does not include the private or heavy artifacts
needed to reproduce the laboratory outputs bit-for-bit.

## Required External Artifacts

Users must prepare local versions of:

- Input25 tiled GeoTIFFs
- final reference samples
- Mato Grosso boundary
- training shards
- optional C10 mask tiles

`configs/paths.example.yaml` shows the expected public directory layout.

## Scaling Rules

Training shards are already normalized to the `0-1` range and must not be
divided by `scale_u16` during training or evaluation.

Input25 GeoTIFFs are expected as `uint16` values in the `0-10000` range and are
scaled by `scale_u16` during full-tile inference.

## Workflow

The public workflow is:

1. prepare or provide final samples;
2. rasterize samples on the Input25 grid;
3. build training shards;
4. train a selected model;
5. evaluate validation/test metrics across thresholds;
6. infer full tiles;
7. binarize probabilities at common thresholds;
8. mosaic the tiles;
9. clip to Mato Grosso for the main area product;
10. optionally apply C10 as a complementary diagnostic mask.

## Interpretation

The selected threshold for each model minimizes the absolute difference between
the Mato Grosso clipped mapped area and the IBGE/PAM 2023 aggregate reference.
This criterion is useful for model comparison but is not a substitute for
pixel-level validation or spatial quality assessment.

Results depend on the exact data, samples, splits, and model checkpoints used.
