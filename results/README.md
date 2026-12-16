# Archived benchmark tables

These are lightweight outputs of the submitted 2023 Mato Grosso experiment. All prediction comparisons use 0.50 without an agricultural mask. Areas are hectares. CSVs preserve source values rather than estimates reconstructed from manuscript rounding. The public copies use UTF-8 and normalised line endings.

| File | Original archive path (not a runtime path) | Interpretation |
|---|---|---|
| [model_results_v2.csv](model_results_v2.csv) | `experiment_v2/results/model_results_v2.csv`, consolidated after area verification | Seven rows. Internal scores and external recall are fractions; state difference and municipal WAPE are percentages. |
| [municipal_long.csv](municipal_long.csv) | `scientific_enrichment/outputs/tables/municipal_long.csv` | 141 municipalities × seven models. Positive differences indicate mapped area above PAM. Missing PAM is blank. Closest/farthest compare models at a fixed threshold, not alternative thresholds. |
| [votes.csv](votes.csv) | `scientific_enrichment/outputs/tables/votes.csv` | Votes 0–7. The zero row has no share of the positive union. |
| [pairs.csv](pairs.csv) | `scientific_enrichment/outputs/tables/pairs.csv` | All 21 distinct pairs, including exclusive areas and area-weighted agreement. |
| [jaccard_matrix.csv](jaccard_matrix.csv) | `scientific_enrichment/outputs/tables/jaccard_matrix.csv` | Symmetric matrix with model names on both axes. |
| [unet_hrnet_location.csv](unet_hrnet_location.csv) | `scientific_enrichment/outputs/tables/unet_hrnet_location.csv` | Municipal decomposition plus the source's UNASSIGNED grid residual, not a 142nd municipality. |
| [fragmentation_metrics_v2.csv](fragmentation_metrics_v2.csv) | `finalization/fragmentation_metrics_v2.csv` | Selected original columns for eight-neighbour fragmentation; local paths, timing and ancillary diagnostics excluded. |

Current scripts write to `outputs/benchmark/results/` and `outputs/spatial/`, not to these historical paths. The enriched municipal table joins several analysis outputs; the municipal scripts regenerate its core area and PAM values, not every auxiliary annotation. See [definitions](../docs/spatial.md).
