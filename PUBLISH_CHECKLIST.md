# Publish Checklist

- [x] README updated for the final Input25 model-comparison round.
- [x] Documentation updated.
- [x] New comparison figures copied and referenced in `README.md`.
- [x] Spatial example panels renamed with descriptive public filenames.
- [x] Public configs use generic paths.
- [x] No raw raster data included.
- [x] No real samples included.
- [x] No training shards included.
- [x] No checkpoints included.
- [x] No full inference outputs included.
- [x] No local absolute paths expected in public files.
- [x] C10 described as complementary diagnostic analysis, not the main product.
- [x] Main area product described as Mato Grosso clipped map without agricultural mask.
- [ ] Human review before GitHub publication.

## Expected External Artifact Layout

```text
data/input25/
data/samples/samples_final.gpkg
data/boundaries/mt_boundary.gpkg
data/c10mask/
data/shards/final_round_robin/
outputs/runs/<run_name>/
```

The repository should remain lightweight and should not include the external
artifacts above.
