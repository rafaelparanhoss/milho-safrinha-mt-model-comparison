# Second-season maize mapping in Mato Grosso

**Seven classifiers, one optical–SAR input, one decision threshold.** This repository accompanies *Benchmarking Seven Classification Models for Statewide Second-Season Maize Mapping: A Multi-Criteria Evaluation Using Optical–SAR Data*, submitted to the *International Journal of Remote Sensing*. It describes the 2023 experiment in Mato Grosso, Brazil. The manuscript has not been accepted or published by the journal.

In Brazil, second-season maize is often sown after soybean harvest. Planting dates vary across the state, so fields of the same crop can look quite different on a single date. We compared pixel classifiers and segmentation networks using the same seasonal observations. We asked three separate questions: how well did each model classify labelled pixels, how closely did its estimated area match agricultural statistics, and **where did the maps disagree?**

[Results](results/) · [Input25 and data sources](docs/inputs.md) · [Run the workflow](docs/reproducibility.md) · [Model settings](docs/models.md) · [Spatial methods](docs/spatial.md)

<img src="figures/Figure_01.png" alt="Mato Grosso in Brazil and the distribution of agricultural areas across three biomes" width="650">

*Study area. MapBiomas Collection 10 agricultural areas provide context only. No agricultural mask was applied to the benchmark predictions.*

## Same area, different fields

U-Net 2D and HRNet Lite differed by **10,459 ha** in statewide totals. Yet **786,739 ha** were mapped as maize by only one of the two networks. Within municipalities, opposite differences cancelled out over **618,662 ha (78.64%)** of that gross disagreement. Their maize Jaccard index was 0.898. A small difference in totals says little about the location of individual fields.

![Gross disagreement and signed net difference between U-Net 2D and HRNet Lite by municipality](figures/Figure_06.png)

## Benchmark results

All models used a probability threshold of **0.50**. Internal scores refer to labelled test pixels. External detection is the number of detections among 551 map-derived, maize-only reference points. These points cannot measure false positives. Municipal WAPE uses 123 paired planted-area records. The statewide PAM/IBGE benchmark was **7,357,929 ha**.

| Model | Overall accuracy | Precision | Recall | F1 | IoU | External detection | Mapped ha | WAPE |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| U-Net 2D | 0.9841 | 0.9962 | 0.9675 | 0.9816 | 0.9639 | 431/551 (78.22%) | 7,292,079 | 13.12% |
| DeepLabV3+ | 0.9812 | 0.9814 | 0.9757 | 0.9785 | 0.9580 | 430/551 (78.04%) | 7,837,243 | 15.12% |
| FCN/VGG | 0.9888 | 0.9850 | 0.9896 | 0.9873 | 0.9749 | 478/551 (86.75%) | 8,089,789 | 16.89% |
| U-Net++ | 0.9864 | 0.9853 | 0.9838 | 0.9845 | 0.9695 | 454/551 (82.40%) | 7,878,807 | 15.36% |
| XGBoost | 0.9743 | 0.9635 | 0.9786 | 0.9710 | 0.9436 | 475/551 (86.21%) | 8,883,727 | 26.57% |
| Random Forest | 0.9697 | 0.9594 | 0.9719 | 0.9656 | 0.9336 | 462/551 (83.85%) | 8,696,481 | 26.06% |
| HRNet Lite | 0.9837 | 0.9948 | 0.9680 | 0.9812 | 0.9631 | 432/551 (78.40%) | 7,281,620 | 12.78% |

FCN/VGG had the highest test F1 and external detection. U-Net 2D came closest to the statewide planted area, while HRNet Lite had the lowest municipal WAPE. See the [unrounded table](results/model_results_v2.csv), [municipal differences](figures/Figure_05.png) and [statewide predictions](figures/Figure_S2.png).

### Agreement and fragmentation

Of the 10.98 million ha mapped as maize by at least one model, **56.55%** were identified by all seven. The remaining 43.45% received one to six votes. Agreement measures consistency between models, not correctness.

<img src="figures/Figure_07.png" alt="Statewide maize vote count, distribution within the union and pairwise Jaccard indices" width="660">

The networks produced 3.11–5.24 connected components per 1,000 ha of mapped maize, compared with 446.47–502.31 for the tree classifiers. Components smaller than 1 ha accounted for less than 0.09% of the networks' mapped area and 7.58–8.22% for the tree classifiers. Components are groups of adjacent pixels, not cadastral fields.

![Component density and share of maize in components smaller than one hectare](figures/Figure_08.png)

## Workflow and repository

1. **Imagery** · [Earth Engine](gee/) combines Landsat 8/9 and Sentinel-2 reflectance and EVI2 with valid counts and monthly Sentinel-1 observations. The nominal Input25 design has 14 optical, two count and nine SAR channels on a 30 m grid. **Read the [band-order caveat](docs/inputs.md#band-order-and-reproducibility) before rebuilding inputs.** The archived exporter and the substitution script use different conventions.
2. **References** · [Preparation](src/v3_direct/) and [V2 scripts](revision_v2/src/) retain the original splits after a 500 m exclusion around external points. The 2,188 retained polygons support 8,400 balanced patches of 256 × 256 pixels.
3. **Training** · [Tree classifiers](src/experimental_tabular/) sample labelled pixels; [segmentation models](src/experimental_models/) use patches. [Configuration files](revision_v2/experiment_v2/configs/) define the seven runs.
4. **Prediction and evaluation** · Classify 169 tiles, mosaic, clip to Mato Grosso and calculate geodesic areas. Compare against test labels, external points and municipal PAM/IBGE data. No model-specific threshold selection.
5. **Spatial comparisons** · [Agreement and location](revision_v2/scientific_enrichment/scripts/), [fragmentation](revision_v2/finalization/scripts/) and [figure scripts](revision_v2/IJRS_scientific_revision/03_figures/scripts/). [Results and provenance](results/README.md) document the archived tables.

## Getting started

From the repository root with Python 3.11:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python revision_v2/src/07_train_all_models_v2.py --help
```

On Windows PowerShell activate with `.\.venv\Scripts\Activate.ps1` instead. Tests require no private data. To run the experiment, follow the [input checklist](inputs/README.md) and [ordered commands](docs/reproducibility.md). For example, **after** preparing and checking the shards:

```bash
python revision_v2/src/07_train_all_models_v2.py --model unet2d --execute
python revision_v2/src/08_run_v2_posttraining.py --stage evaluate --model unet2d
```

The tables and previews can be inspected without training. The manually interpreted polygons and additional derived products are available from the corresponding author upon reasonable request. Original imagery stacks, point files, checkpoints and full-resolution predictions are not distributed here. Exact replication depends on the original inputs, their order and the runtime environment. The historical Git commits describe a different experiment; do not combine their settings or outputs with this release.

## Authors and citation

Rafael Nectoux Paranhos, Kênia Samara Mourão Santos, Paulo Domingos Pires Teixeira Junior and Eliseu José Weber. *Benchmarking Seven Classification Models for Statewide Second-Season Maize Mapping: A Multi-Criteria Evaluation Using Optical–SAR Data*. Submitted manuscript, International Journal of Remote Sensing.

[Earlier SSRN preprint](https://doi.org/10.2139/ssrn.7316547) · [Software citation](CITATION.cff). The preprint DOI does not identify the submitted revision. Cite the software commit used.

The [MIT licence](LICENSE) applies to the project code. It does not grant rights to third-party imagery, source datasets or article artwork. Consult the [data sources](docs/inputs.md) and [figure credits](figures/README.md) before reuse.
