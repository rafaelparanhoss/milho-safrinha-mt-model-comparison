# Model Comparison

The current comparison evaluates seven final models trained and evaluated with
the same Input25 stack, final corrected samples, and common train/validation/test
splits:

- U-Net 2D
- U-Net++
- DeepLabV3+
- HRNet-lite
- FCN/VGG-like
- Random Forest
- XGBoost

## Threshold Selection

The evaluated thresholds are:

```text
0.25
0.50
0.70
```

For each model, the selected threshold is the one whose mapped area is closest
to the IBGE/PAM 2023 aggregate reference area.

The area used for this selection is the prediction clipped to the Mato Grosso
boundary, without applying the C10 agricultural mask.

## Metrics

The public figures summarize:

- IoU
- F1
- Accuracy

Metrics are read from the primary validation or primary test split at the
selected threshold for each model. The validation card uses `primary_val`; the
test card uses `primary_test`.

## Area Products

Main product:

```text
Mato Grosso clipped full map, no agricultural mask
```

Complementary diagnostic product:

```text
C10 agricultural-mask-constrained map
```

The C10 product is useful for spatial diagnosis and false-positive inspection,
but it is not the main area product in the current comparison.

## Reference Area

IBGE/PAM is used as an aggregate statewide area reference. It does not replace
pixel-level validation and should be interpreted together with metrics and
visual inspection.
