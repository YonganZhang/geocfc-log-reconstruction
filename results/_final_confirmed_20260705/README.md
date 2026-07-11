# Confirmed result evidence

This directory is the source of truth for the manuscript tables and data-driven figures. It contains released evidence, not a claim that every result can be regenerated from a single checkpoint.

## Files

| Path | Purpose |
|---|---|
| `table1_reconstruction.csv` | Ten-model DTC reconstruction ranking, including R², MAE, and the manuscript parameter column. |
| `table2_classification.csv` | Ten-model lithofacies ranking with accuracy, weighted F1, and parameters. |
| `table4_recon_with_depth_and_features.csv` | 118,291 depth-resolved DTC reference/prediction rows used by the reconstruction figures. |
| `source_data/geocfc_npz/*.npz` | Three normalized `lnn_v3a` fold-prediction files whose arithmetic mean produces the released GeoCfC DTC prediction. |
| `source_data/classification/*.csv` | Per-sample classification predictions for all ten models, 122,397 rows per model. |
| `source_data/reconstruction/*.json` | Model-level reconstruction reports retained for provenance. |

## Locked reconstruction evidence

The three fold-prediction files contain `blind_pred_norm`, `blind_y_norm`, `tgt_mean`, and `tgt_std`. The released GeoCfC curve is computed as:

```text
prediction = mean(fold0, fold1, fold2) * tgt_std + tgt_mean
reference  = blind_y_norm * tgt_std + tgt_mean
```

This reconstruction exactly matches the `DTC_true` and `GeoCfC_pred` columns in `table4_recon_with_depth_and_features.csv` within floating-point tolerance and gives:

- R² = 0.8562734…
- MAE = 7.5108… μs/m
- 118,291 evaluated depth samples

The fold files originate from the `lnn_v3a` training path. With the released code and project vocabulary, one `lnn_v3a` reconstruction member has 103,417 trainable parameters. The 103 K value in the manuscript table is therefore a rounded per-member count; the released headline curve is the mean of three members.

## Locked classification evidence

Each classification CSV contains:

```text
sample_id,true_label,pred_label
```

For all ten models:

- `sample_id` is contiguous from 0 to 122,396.
- Independently recomputed accuracy and weighted F1 match `table2_classification.csv` after four-decimal rounding.
- When the separately downloaded FORCE 2020 `hidden_test.csv` is present, `true_label` matches `FORCE_2020_LITHOFACIES_LITHOLOGY` with zero row-order mismatches.

The GeoCfC classification evidence gives accuracy 0.7354 and weighted F1 0.7500. Autoformer has accuracy 0.7345 and weighted F1 0.7546, so the paper's classification conclusion is intentionally limited to the narrow accuracy ranking.

## Boundaries

- The FORCE 2020 raw dataset is not redistributed here; download it from Zenodo.
- Baseline depth-resolved reconstruction predictions are not available, so the repository does not draw baseline reconstruction curves.
- Runtime, memory, disk-footprint, and deployment-speed claims require a fresh hardware-controlled benchmark and are not part of this evidence release.
- The repository does not provide a single checkpoint that independently reproduces the three-fold averaged DTC headline result.

Run `python3 code/verify_release.py` from the repository root to audit the released evidence.
