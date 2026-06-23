# Data Sources

This repository does not distribute the real raster data, reference samples,
training shards, masks, checkpoints, or statewide outputs. It provides the
public code, configuration templates, documentation, and final comparison
figures.

## Input25

The experiment uses a 25-channel multisensor input stack organized as tiled
GeoTIFFs. The stack combines information from:

- Landsat 8/9 optical imagery
- Sentinel-2 optical imagery
- Sentinel-1 SAR imagery
- optical valid-count layers

The public configuration assumes the user prepares these tiles locally under a
generic path such as:

```text
data/input25/
```

The laboratory tiles used for the comparison were stored as `uint16` values in
the `0-10000` range. Training shards store normalized `float32` arrays in the
`0-1` range.

## Reference Samples

The real sample geometries are not included. Public configs refer to a generic
sample path:

```text
data/samples/samples_final.gpkg
```

The sample file must contain the class labels and split information expected by
the data-preparation scripts.

## Boundaries and Complementary Masks

The Mato Grosso boundary is expected at:

```text
data/boundaries/mt_boundary.gpkg
```

The C10 agricultural mask is optional for the main comparison and is used only
as a complementary diagnostic product:

```text
data/c10mask/
```

The main area comparison uses the prediction clipped to Mato Grosso, without
applying the agricultural mask.
