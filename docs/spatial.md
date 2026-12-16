# Evaluation and spatial analysis

## Three reference frames

- **Internal:** use labelled test pixels only. Report overall accuracy, precision (user's accuracy), recall (producer's accuracy), F1 and intersection over union for maize. A test pixel is not a new field or an independently sampled statewide area unit.
- **External:** sample each clipped binary map at 551 positive locations. Detection is positives divided by valid locations; omission is its complement. The release checks all 551 are valid. No external precision or full confusion matrix is identifiable. Separation applies to labelled polygons, not image context: 117, 32 and 40 points fell inside train, validation and test patch footprints respectively. These are not necessarily disjoint sets. Their external labels were not used in training.
- **PAM/IBGE:** the state comparison is against 7,357,929 planted hectares. Municipal WAPE is `100 × Σ|mapped − PAM| / ΣPAM` over the same 123 municipalities with nonmissing, nonnegative PAM. Do not fill the other 18 with zero. PAM is an area benchmark, not a pixel label.

State areas use geodesic WGS84 cell areas by raster row after clipping. Municipal areas use the original probability grids, threshold 0.50, municipal polygons rasterised with `all_touched=false` and tile ownership rules. These supports differ slightly. Do not substitute a sum of municipal areas or a nominal 900 m² intermediate estimate for the state result. Filenames ending in `_masked.tif` in the mosaic scratch directory denote a binary display derivative, not an agricultural mask; clipping uses `_binary_thr_0p50_mosaic.tif`.

## Comparing maps

The [agreement script](../revision_v2/scientific_enrichment/scripts/agreement.py) checks grid equality and a shared valid mask, then packs seven binary predictions into one integer per pixel. From the least significant bit: U-Net 2D, U-Net++, DeepLabV3+, FCN/VGG, HRNet Lite, Random Forest, XGBoost. A valid zero is different from nodata (255). Vote counts measure how many models map maize. Union percentages exclude zero votes. Pairwise maize Jaccard is intersection area divided by union area, excluding joint negatives from the denominator.

For U-Net 2D and HRNet Lite, let `U` and `H` be areas mapped exclusively by each model within one municipality. Gross disagreement is `U + H`, net difference is `U − H`, and the offset is `U + H − |U − H|`. Sum offsets **after** taking the absolute value in each municipality. The offset share is this sum divided by total gross disagreement. It is not determined by the two statewide totals alone.

[Fragmentation](../revision_v2/finalization/scripts/01_fragmentation.py) uses eight-neighbour connected maize pixels, reconciling components across stripe boundaries. Density equals 1,000 times the component count divided by mapped maize hectares. The small-component percentage divides the area in components strictly below 1 ha by total mapped maize area. No component is removed from the maps. Neither metric measures field size directly.
