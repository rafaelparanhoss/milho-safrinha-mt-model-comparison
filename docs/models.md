# Model configurations

The [seven YAML files](../revision_v2/experiment_v2/configs/models/) define the runs. The public wrappers use relative project paths. Training settings are retained; the release restricts evaluation and output maps to 0.50. Neither PAM nor the external points select a threshold.

**Shared design.** Seed 42. Class-stratified 70/15/15 polygon split before the external separation rule. Exclude the 17 original polygons within or touching the 500 m distance limit in EPSG:5880, without reassigning splits. Of the 2,188 retained polygons, 1,085 are maize and 1,103 non-maize; 1,530 train, 329 validation, 329 test. Rasterise on the image grid with `all_touched=false`. Label bands are train, test, validation; unlabelled pixels are 255, not negatives.

**Patches.** Round-robin tile sampling with 50% positive patches in each split: 6,000 train, 1,200 validation, 1,200 test. A positive patch has at least 200 maize pixels; a negative patch has fewer than 200 maize and at least 200 non-maize pixels. This balances patches, not the pixel frequencies inside them. The shard builder stores 256 × 256 × 25 float inputs after dividing by 10,000. The [patch configuration](../revision_v2/experiment_v2/configs/patches_revision_v2_500m.yaml) specifies candidate limits and 32 patches per full shard.

**Tree models.** [Tabular training](../src/experimental_tabular/train_tabular_model.py) samples labelled training pixels from the shards, up to 8,000 per class per shard and 800,000 per class overall. Random Forest uses 300 trees, unrestricted depth, square-root feature sampling and minimum leaf size 1. XGBoost uses 500 estimators, depth 6, learning rate 0.05, row and column fractions 0.8, histogram trees and binary logistic output.

**Segmentation.** AdamW, 32 base channels, 20 epochs maximum, validation F1 checkpoint selection and early stopping patience 6 in the supplied configurations. Automatic device selection, mixed precision on CUDA. No pretrained weights are bundled.

| Model | Batch × accumulation | Initial LR | Weight decay | Loss |
|---|---:|---:|---:|---|
| U-Net 2D | 4 × 1 | 0.0003 | 0.0001 | BCE + 0.3 Dice |
| U-Net++ | 2 × 2 | 0.00005 | 0.0005 | BCE + 0.3 Tversky |
| DeepLabV3+ | 2 × 2 | 0.0001 | 0.0001 | BCE + 0.3 Dice |
| FCN/VGG | 2 × 2 | 0.0001 | 0.0001 | BCE + 0.3 Dice |
| HRNet Lite | 2 × 2 | 0.0001 | 0.0001 | BCE + 0.3 Dice |

U-Net++ uses dropout 0.2, no deep supervision and Tversky parameters α = 0.7, β = 0.3. The executable [factory](../src/experimental_models/models/factory.py) and individual YAMLs specify the architecture details.
