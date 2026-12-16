# Data sources and Input25

See the [file tree](../inputs/README.md) for placement. Neither Earth Engine access nor a local data directory is needed to read the results.

## Optical and radar imagery

The [Earth Engine script](../gee/export_input25_mt2023_l8l9_s2_s1.js) uses public collections. Enter it in the [Code Editor](https://code.earthengine.google.com/) with your own authorised project and Drive destination. The sample filter geometry is the export envelope, not a private asset. Match the original coverage geometry where available. Use `BATCH_START` and `BATCH_SIZE` to limit tasks. The two modes create separate tasks; submitting them consumes user resources.

- **Landsat 8 and 9:** `LANDSAT/LC08/C02/T1_L2` and `LANDSAT/LC09/C02/T1_L2`. Use SR_B2–7 in order, scale by 0.0000275 and subtract 0.2. Require land cloud cover below 70%, QA_PIXEL bits 0–5 clear and QA_RADSAT equal to zero.
- **Sentinel-2:** join `COPERNICUS/S2_SR_HARMONIZED` (scene cloudiness at most 80%) with `COPERNICUS/S2_CLOUD_PROBABILITY` by system index. Require probability below 50 and exclude SCL 0, 1, 3, 8, 9, 10 and 11. Scale B2, B3, B4, B8A, B11 and B12 by 0.0001 with bilinear resampling.
- Compute `EVI2 = 2.5 × (NIR − RED) / (NIR + 2.4 × RED + 1)` per observation. Merge the optical collections and take per-band temporal medians. Count valid red observations per window; fill missing counts with 0, cap at 60 and divide by 60.
- **Sentinel-1:** `COPERNICUS/S1_GRD`, IW with VV and VH. Calculate VV minus VH before taking monthly medians of the three channels in March, April and May 2023.
- Apply the fixed `OPTICAL_CLAMPS` and `SAR_CLAMPS` in the script, linearly rescale to [0,1], multiply by 10,000, round and encode UInt16. The bounds predate the study splits; their original estimation procedure is not documented. They were not fitted to the current partitions.

The grid has 13 × 13 one-degree cells. Lower-left corners run from −62 to −50 longitude and −19 to −7 latitude inclusive. The export requests 30 m cloud-optimised GeoTIFFs without a custom affine transform. Use aligned geographic grids (the state analyses expect EPSG:4326). Example: `v3_input25_mt_2023_l8l9_s2_s1_input25_x-50p00_y-14p00.tif`. Match by coordinate tag, not file listing order. Earth Engine dates have exclusive upper endpoints; dates below are inclusive.

## Band order and reproducibility

The published design and the recovered files need to be distinguished. The archived exporter starts with 1 March–15 May and 1 March–31 May. The local substitution step replaces the first optical window with **1 April–15 May**. Run `EXPORT_INPUT8 = false` for the raw 25-band stack. The `true` option reconstructs the companion seven optical bands plus count using the same function and the April start. The original separate eight-band task and its private geometry were not recovered.

Optical order in each window: blue, green, red, NIR, SWIR1, SWIR2, EVI2. SAR triplets: VV, VH, VV minus VH. Indices are one-based.

| Positions | Archived raw exporter | Substitution writes | Description assigned by Python |
|---|---|---|---|
| 1–7 | March–15 May optical | Input8 1–7 | April–15 May optical |
| 8–14 | March–31 May optical | Raw 8–14 | March–31 May optical |
| 15–16 | Two original valid counts | Raw 15–16 | March VV and VH |
| 17–23 | March triplet, April triplet, May VV | Raw 17–23 | March difference, April and May triplets |
| 24 | May VH | Input8 8 | April–15 May count |
| 25 | May difference | Raw 25 | March–31 May count |

**Do not use band descriptions to reorder a trained model's input.** If the raw file follows the archived JS order, substitution overwrites May VH and retains both raw counts. If the raw file already has SAR in 15–23 and counts in 24–25, the descriptions match. A saved diagnostic based on count quantisation classified 163 tiles as consistent with the former layout, four with the latter and two as unresolved. This is indirect evidence, not a verified source manifest for every band. All models consume stored indices in order. The release preserves that operation, not a retrospective correction. Use the original substituted tiles for faithful replication; a new export cannot establish byte equivalence.

## Other sources

- [IBGE SIDRA, PAM table 839](https://sidra.ibge.gov.br/tabela/839): planted area, second-season maize, 2023, hectares. Join to [IBGE municipal boundaries](https://www.ibge.gov.br/geociencias/organizacao-do-territorio/malhas-territoriais/15774-malhas.html) using matching 2023 municipality codes. Retain missing records. The separate state boundary is for Mato Grosso.
- [Garofalo et al. (2026), Supplementary Data 1](https://doi.org/10.1038/s44264-026-00153-w): 2,000 map-derived 2023 maize points; 551 within or touching the state. These are externally generated positive references, not a complete independent binary ground survey.
- Manually interpreted reference polygons and additional derived products: request from the corresponding author. [MapBiomas](https://brasil.mapbiomas.org/) Collection 10 appears only as cartographic context in the study-area preview.

Observe the providers' respective terms and attribution requirements for Landsat (USGS), Copernicus Sentinel data, IBGE, MapBiomas and supplementary data. No private asset IDs or authentication files are required in source control.
