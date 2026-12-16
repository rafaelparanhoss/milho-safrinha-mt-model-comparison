# Archived benchmark tables

These are lightweight outputs of the submitted 2023 Mato Grosso experiment. All prediction comparisons use 0.50 without an agricultural mask. Areas are hectares. CSVs preserve source values rather than estimates reconstructed from manuscript rounding. The public copies use UTF-8 and normalised line endings.

| File | Related analysis | Interpretation |
|---|---|---|
| [model_results.csv](model_results.csv) | [summary](../src/evaluation/summary.py) | Seven rows. Internal scores and external recall are fractions; state difference and municipal WAPE are percentages. |
| [municipal_area_comparison.csv](municipal_area_comparison.csv) | [municipal](../src/evaluation/municipal.py) | 141 municipalities × seven models. Positive differences indicate mapped area above PAM. Missing PAM is blank. Closest/farthest compare models at a fixed threshold, not alternative thresholds. |
| [model_agreement_votes.csv](model_agreement_votes.csv) | [agreement](../src/spatial_analysis/agreement.py) | Votes 0–7. The zero row has no share of the positive union. |
| [pairwise_agreement.csv](pairwise_agreement.csv) | [agreement](../src/spatial_analysis/agreement.py) | All 21 distinct pairs, including exclusive areas and area-weighted agreement. |
| [jaccard_matrix.csv](jaccard_matrix.csv) | [agreement](../src/spatial_analysis/agreement.py) | Symmetric matrix with model names on both axes. |
| [unet_hrnet_location.csv](unet_hrnet_location.csv) | [agreement](../src/spatial_analysis/agreement.py) | Municipal decomposition plus the source's UNASSIGNED grid residual, not a 142nd municipality. |
| [fragmentation_metrics.csv](fragmentation_metrics.csv) | [fragmentation](../src/spatial_analysis/fragmentation.py) | Selected original columns for eight-neighbour fragmentation; local paths, timing and ancillary diagnostics excluded. |

Current scripts write to `outputs/benchmark/results/` and `outputs/spatial/`, not to this directory. The enriched municipal table joins several analysis outputs; the municipal scripts regenerate its core area and PAM values, not every auxiliary annotation. See [definitions](../docs/spatial.md).
