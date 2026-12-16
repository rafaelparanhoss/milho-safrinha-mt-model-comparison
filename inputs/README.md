# Local inputs

Paths below are relative to the repository root, **not** to this folder. Keep data outside version control. See [sources and processing](../docs/inputs.md).

```text
data/
  raw/input25/                  169 original 25-band .tif files
  raw/input8/                   169 matching eight-band .tif files
  raw/input25_model/            169 model-ready .tif files
  vector/limits/mt_boundary.gpkg
  vector/MT_Join_2023.shp
  vector/samples_final.gpkg
  vector/sample_points_2nd_crop_corn_2023.shp
  processed/samples_final_split.gpkg
  processed/external_validation_mt_2023_candidate.gpkg
  processed/samples_split_500m.gpkg
```

- Use either the original model-ready stack **or** the raw stacks and substitution step. Each set must have one file per tile ID, matching CRS, dimensions and affine grid. Use the same 25-channel order for patch extraction and prediction.
- Use a single Mato Grosso polygon or multipolygon in the state GeoPackage, SIRGAS 2000 (EPSG:4674). The municipal shapefile needs all 141 polygons for 2023, unique `NM_MUN` names and numeric `mt_join_ar` (planted ha; null for missing, not zero). Include shapefile sidecars and correct name encoding.
- The external shapefile contains Point geometries in EPSG:4674, unique `id`, `2nd_crop` = `corn` and `year` = 2023. The subset script creates the candidate GeoPackage. Use the filename stem as the single layer name for sample GeoPackages.
- Original reference: valid, non-empty Polygon/MultiPolygon geometries in EPSG:4674, integer `class` (1 maize, 0 non-maize), `subclass` (original category), and, after splitting, `split` (`train`, `val`, `test`). Retain feature order and class coding. For a previously prepared filtered GeoPackage with a different layer name, set `samples_split_layer` in `configs/labels.yaml` accordingly. A supplied original split can replace the split step; the filtered file can replace both splitting and exclusion.
- For **your own sample**, provide a separate, equivalently structured filtered layer and set `samples_split_gpkg` and `samples_split_layer` in a local copy of [labels.yaml](../configs/labels.yaml). You can also use [split.yaml](../configs/split.yaml) to split your unsplit layer. Apply your study's separation protocol before rasterising. The original 2,205/551/17 count checks are intentionally strict; they do not validate arbitrary cohorts. Sampling quotas, tile coverage and downstream territorial gates are study-specific. Results with other samples are a new experiment.

Optional local plots require files in `data/figure_inputs/`: `rgb_composite_mt.tif` (NIR, SWIR1, red), `aoi_candidates_ranked.csv` (`candidate_id` matching the renderer's `ROWS`, quoted `bbox_epsg4326` as comma-separated west,south,east,north), or `canonical_input.vrt` (model-ready stack aligned to the clipped map grid) and `candidate_cases.csv` (`case_id` as a safe file stem, integer `x,y,width,height` in pixel coordinates). Do not publish these inputs or rendered reference masks.
