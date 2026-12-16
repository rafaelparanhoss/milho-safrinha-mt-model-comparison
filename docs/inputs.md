# Data sources and Input25

See the [file tree](../inputs/README.md) for placement. Neither Earth Engine access nor a local data directory is needed to read the results.

## Optical and radar imagery

The [Earth Engine script](../gee/export_input25_mt2023_l8l9_s2_s1.js) uses public collections. Enter it in the [Code Editor](https://code.earthengine.google.com/) with your own authorised project and Drive destination. The sample filter geometry is the export envelope, not a private asset. Match the original coverage geometry where available. Use `BATCH_START` and `BATCH_SIZE` to limit tasks. The two modes create separate tasks; submitting them consumes user resources.

- **Landsat 8 and 9:** `LANDSAT/LC08/C02/T1_L2` and `LANDSAT/LC09/C02/T1_L2`. Use SR_B2–7 in order, scale by 0.0000275 and subtract 0.2. Require land cloud cover below 70%, QA_PIXEL bits 0–5 clear and QA_RADSAT equal to zero.
- **Sentinel-2:** join `COPERNICUS/S2_SR_HARMONIZED` (scene cloudiness at most 80%) with `COPERNICUS/S2_CLOUD_PROBABILITY` by system index. Require probability below 50 and exclude SCL 0, 1, 3, 8, 9, 10 and 11. Scale B2, B3, B4, B8A, B11 and B12 by 0.0001 with bilinear resampling.
- Compute `EVI2 = 2.5 × (NIR − RED) / (NIR + 2.4 × RED + 1)` per observation. Merge the optical collections and take per-band temporal medians. Count valid red observations per window; fill missing counts with 0, cap at 60 and divide by 60.
- **Sentinel-1:** `COPERNICUS/S1_GRD`, IW with VV and VH. Calculate VV minus VH before taking monthly medians of the three channels in March, April and May 2023.
- Apply the fixed `OPTICAL_CLAMPS` and `SAR_CLAMPS` in the script, linearly rescale to [0,1], multiply by 10,000, round and encode UInt16. The bounds predate the study splits; their original estimation procedure is not documented. They were not fitted to the current partitions.

The grid has 13 × 13 one-degree cells. Lower-left corners run from −62 to −50 longitude and −19 to −7 latitude inclusive. The export requests 30 m cloud-optimised GeoTIFFs without a custom affine transform. Use aligned geographic grids (the state analyses expect EPSG:4326). Match by coordinate tag, not file listing order. Earth Engine dates have exclusive upper endpoints; dates below are inclusive.

## Input25 band order

The author inspected `v3_input25_mt_2023_l8l9_s2_s1_input25_x-62p00_y-7p00.tif` with Rasterio. All 25 band descriptions match `NEW_BAND_NAMES` in the [Python preparation script](../src/data/input25.py), in this order:

| Bands (1-based) | Channels in recorded order | Period (2023) |
|---|---|---|
| 1–7 | Blue, green, red, NIR, SWIR1, SWIR2, EVI2 | 1 April–15 May |
| 8–14 | Same seven optical channels | 1 March–31 May |
| 15–23 | VV, VH, VV − VH per month | March, April, May |
| 24–25 | Valid optical observation counts | 1 April–15 May, then 1 March–31 May |

**Raw export versus prepared inputs.** With `EXPORT_INPUT8 = false`, the Earth Engine script starts both optical windows on 1 March and places counts at 15–16 and SAR at 17–25. Python replaces only bands 1–7 and 24 from the April–May companion (`EXPORT_INPUT8 = true`), then assigns all 25 descriptions without reordering the other bands. The models use stored channel positions, not names. The recovered tile confirms the labels, not the underlying values or the order of every tile. Use the original prepared inputs or an equivalent stack for replication.

## Other sources

- [IBGE SIDRA, PAM table 839](https://sidra.ibge.gov.br/tabela/839): planted area, second-season maize, 2023, hectares. Join to [IBGE municipal boundaries](https://www.ibge.gov.br/geociencias/organizacao-do-territorio/malhas-territoriais/15774-malhas.html) using matching 2023 municipality codes. Retain missing records. The separate state boundary is for Mato Grosso.
- [Garofalo et al. (2026), Supplementary Data 1](https://doi.org/10.1038/s44264-026-00153-w): 2,000 map-derived 2023 maize points; 551 within or touching the state. These are externally generated positive references, not a complete independent binary ground survey.
- Manually interpreted reference polygons and additional derived products: request from the corresponding author. [MapBiomas](https://brasil.mapbiomas.org/) Collection 10 appears only as cartographic context in the study-area preview.

Observe the providers' respective terms and attribution requirements for Landsat (USGS), Copernicus Sentinel data, IBGE, MapBiomas and supplementary data. No private asset IDs or authentication files are required in source control.
