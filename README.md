# Second-season maize mapping in Mato Grosso, Brazil

This repository contains the code, model configurations, results and figures for the 2023 statewide comparison of seven classifiers described in *Benchmarking Seven Classification Models for Statewide Second-Season Maize Mapping: A Multi-Criteria Evaluation Using Optical–SAR Data*.

**International Journal of Remote Sensing** · Submitted manuscript

[Benchmark results](#benchmark-results) · [Spatial agreement](#spatial-agreement-and-fragmentation) · [Data sources](docs/inputs.md) · [Reproduction guide](docs/reproducibility.md)

## Scientific context and objectives

In Brazil, farmers often sow second-season maize after harvesting soybean. Differences in planting dates mean that maize fields across Mato Grosso can be at different stages of development on the same observation date.

We compared two pixel-based classifiers and five semantic segmentation networks using the same seasonal imagery. We asked whether models that classified labelled pixels most accurately also reproduced official planted-area estimates, and whether models with similar statewide totals mapped maize in the same places.

## Study area

The analysis covered the entire state of Mato Grosso in 2023. We mapped maize across the state without restricting predictions to a pre-existing agricultural mask.

<p align="center">
  <img src="figures/Figure_01.png" width="680" alt="Location of Mato Grosso in Brazil and distribution of agricultural land across the state's three biomes">
</p>

*Figure 1. Study area and agricultural land in 2023. MapBiomas Collection 10 provides geographic context only.*

## Experimental design

**Imagery.** Input25 combines Landsat 8 and 9, Sentinel-2 and Sentinel-1 observations in **25 bands** at a nominal resolution of **30 m** across **169 tiles**.

| Input | Bands | Observations in 2023 |
|:--|--:|:--|
| Optical reflectance and EVI2 | 14 | Blue, green, red, NIR, SWIR1, SWIR2 and EVI2 for 1 April–15 May and 1 March–31 May |
| Synthetic aperture radar (SAR) | 9 | Monthly medians of VV, VH and VV − VH for March, April and May |
| Valid observation counts | 2 | One count per optical window |

See [Input25 sources and preparation](docs/inputs.md) for the imagery collections, compositing windows and processing steps.

**Reference data.** We retained **2,188 reference polygons** after excluding polygons within 500 m of the **551 external maize points**. The retained polygons kept their original training, validation and test assignments. We sampled **8,400 patches** of 256 × 256 pixels: 6,000 for training, 1,200 for validation and 1,200 for testing. Each split contained equal numbers of positive and negative patches. Unlabelled pixels were ignored.

### Models and decision rule

- **Pixel-based classifiers:** Random Forest and XGBoost used labelled pixels sampled from the training patches.
- **Semantic segmentation networks:** U-Net 2D, U-Net++, DeepLabV3+, FCN/VGG and HRNet Lite used the spatial context of each patch.

All seven classifiers used a **common probability threshold of 0.50**. Pixels with a predicted maize probability of at least 0.50 were classified as maize. Neither external detections nor agricultural statistics were used to select model-specific thresholds.

[Sampling and model settings](docs/models.md) · [Model configurations](configs/models/)

<details>
<summary>Figure S2. Statewide binary maize maps for all seven classifiers</summary>

<img src="figures/Figure_S2.png" width="800" alt="Seven statewide maps of maize and non-maize predictions at the common threshold of 0.50">

</details>

## Benchmark results

The evaluation used three distinct sources of reference information:

- **Internal test pixels:** overall accuracy, maize precision, recall, F1-score and intersection over union (IoU).
- **External maize points:** detections among 551 maize locations. These positive-only data support estimates of detection and omission, but not false positives.
- **Planted area:** the Brazilian Institute of Geography and Statistics (IBGE) reported **7,357,929 ha** in its Municipal Agricultural Production survey (PAM). Municipal weighted absolute percentage error (WAPE) uses the 123 municipalities with reported values.

| Model | Overall accuracy | Precision | Recall | F1 | IoU | External detection | Mapped ha | WAPE |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| U-Net 2D | 0.9841 | 0.9962 | 0.9675 | 0.9816 | 0.9639 | 431/551 (78.22%) | 7,292,079 | 13.12% |
| DeepLabV3+ | 0.9812 | 0.9814 | 0.9757 | 0.9785 | 0.9580 | 430/551 (78.04%) | 7,837,243 | 15.12% |
| FCN/VGG | 0.9888 | 0.9850 | 0.9896 | 0.9873 | 0.9749 | 478/551 (86.75%) | 8,089,789 | 16.89% |
| U-Net++ | 0.9864 | 0.9853 | 0.9838 | 0.9845 | 0.9695 | 454/551 (82.40%) | 7,878,807 | 15.36% |
| XGBoost | 0.9743 | 0.9635 | 0.9786 | 0.9710 | 0.9436 | 475/551 (86.21%) | 8,883,727 | 26.57% |
| Random Forest | 0.9697 | 0.9594 | 0.9719 | 0.9656 | 0.9336 | 462/551 (83.85%) | 8,696,481 | 26.06% |
| HRNet Lite | 0.9837 | 0.9948 | 0.9680 | 0.9812 | 0.9631 | 432/551 (78.40%) | 7,281,620 | 12.78% |

**FCN/VGG** achieved the highest test F1-score (0.9873) and detected the most external maize points (478 of 551). Its mapped area exceeded the statewide PAM estimate by 9.95%. **U-Net 2D** came closest to that estimate (0.89% below), while **HRNet Lite** had the lowest municipal WAPE (12.78%).

[Full-precision results](results/model_results.csv) · [Municipal comparisons](results/municipal_area_comparison.csv) · [Evaluation definitions](docs/spatial.md)

<p align="center">
  <img src="figures/Figure_05.png" width="800" alt="Municipal differences between mapped and reported maize area for each of the seven classifiers">
</p>

*Figure 5. Mapped area minus PAM planted area by municipality. Grey indicates missing PAM data.*

## Spatial agreement and fragmentation

### Similar statewide totals, different locations

**U-Net 2D and HRNet Lite differed by just 10,459 ha in statewide mapped area, yet 786,739 ha were classified as maize by only one of the two networks.** U-Net 2D alone mapped 398,599 ha, and HRNet Lite alone mapped 388,140 ha. Their maize Jaccard index was 0.898.

Within a municipality, areas mapped exclusively by one network can offset areas mapped exclusively by the other. For this pair, **618,662 ha (78.64%)** of gross disagreement cancelled out when the maps were compared through municipal totals. The two panels below show what the net area difference conceals.

<p align="center">
  <img src="figures/Figure_06.png" width="780" alt="Gross spatial disagreement and net mapped area difference between U-Net 2D and HRNet Lite by municipality">
</p>

*Figure 6. Gross disagreement counts all locations where only one network mapped maize. The signed net difference subtracts the HRNet Lite area from the U-Net 2D area in each municipality.*

[Municipal decomposition](results/unet_hrnet_location.csv) · [Pairwise areas and overlap](results/pairwise_agreement.csv)

### Agreement across all seven classifiers

Of the 10.98 million ha mapped as maize by at least one classifier, **56.55%** were mapped by all seven and **14.02%** by only one. Pairwise maize Jaccard indices ranged from 0.674 (DeepLabV3+ and Random Forest) to 0.898 (U-Net 2D and HRNet Lite).

These comparisons measure **agreement between maps**. Without an independent reference at the locations where predictions differ, disagreement does not establish which classifier was correct.

<p align="center">
  <img src="figures/Figure_07.png" width="610" alt="Statewide count of classifiers mapping maize, distribution of positive votes and pairwise maize Jaccard matrix">
</p>

*Figure 7. Each positive vote represents one classifier mapping a pixel as maize. The bar chart uses the area mapped by at least one classifier as its denominator.*

[Vote distribution](results/model_agreement_votes.csv) · [Jaccard matrix](results/jaccard_matrix.csv)

### Fragmentation of mapped maize

We grouped maize pixels connected along an edge or a corner into components. The segmentation networks produced **3.11–5.24 components per 1,000 ha** of mapped maize, compared with **446.47–502.31** for the tree classifiers. Components smaller than 1 ha accounted for less than 0.09% of mapped maize area for each network and 7.58–8.22% for the tree classifiers.

<p align="center">
  <img src="figures/Figure_08.png" width="760" alt="Component density and percentage of maize area in components smaller than one hectare for each classifier">
</p>

*Figure 8. [Fragmentation metrics](results/fragmentation_metrics.csv) describe the spatial pattern of predicted pixels. A connected component need not correspond to an individual field.*

## Repository structure

```text
configs/            Model and workflow settings
docs/               Data sources, methods and reproduction guide
figures/            Scientific figure previews
gee/                Google Earth Engine export script
inputs/             Local input requirements
results/            Archived benchmark tables
src/
  data/             Input preparation, references, patches and quality control
  models/           Classifier definitions and segmentation architectures
  training/         Pixel-based and segmentation training
  inference/        Tile prediction, mosaicking and state clipping
  evaluation/       Internal, external and area comparisons
  spatial_analysis/ Agreement, location and fragmentation
  plotting/         Figure generation
  utils/            File and raster utilities
tests/              Tests using public tables and synthetic data
```

## Getting started

The [archived tables](results/README.md) and [figure previews](figures/README.md) can be viewed without installing software. To run the tests, start in the repository root with Python 3.11:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

On Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`. The tests do not require private data.

To reproduce the experiment, follow the [input checklist](inputs/README.md) and [reproduction guide](docs/reproducibility.md). For example, after preparing the inputs and checking the patch shards, train U-Net 2D and evaluate it on the labelled validation and test pixels:

```bash
python -m src.training.train_models --model unet2d --execute
python -m src.evaluation.internal --model unet2d
```

The guide also covers statewide inference, municipal evaluation and [spatial analysis starting from classified maps](docs/reproducibility.md#starting-with-classified-maps).

## Data availability

The manually interpreted reference polygons and additional derived products are available from the corresponding author upon reasonable request. The repository does not distribute the original polygons, external point files, full imagery stacks, model checkpoints or full-resolution predictions. See [data sources and access](docs/inputs.md#other-sources) for the public source datasets.

## Authors, citation and licence

Rafael Nectoux Paranhos, Kênia Samara Mourão Santos, Paulo Domingos Pires Teixeira Junior and Eliseu José Weber. *Benchmarking Seven Classification Models for Statewide Second-Season Maize Mapping: A Multi-Criteria Evaluation Using Optical–SAR Data*. Submitted manuscript, *International Journal of Remote Sensing*.

The [SSRN preprint](https://doi.org/10.2139/ssrn.7316547) is an earlier version of the work. For the software, use [CITATION.cff](CITATION.cff) and identify the Git commit used.

The [MIT licence](LICENSE) covers the project code. It does not extend to third-party imagery, source datasets or article artwork. See the [data sources](docs/inputs.md) and [figure credits](figures/README.md).
