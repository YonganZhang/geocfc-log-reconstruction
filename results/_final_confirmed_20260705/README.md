# Manuscript result data

This directory contains the result tables and sample-level data used by the GeoCfC manuscript and its data-driven figures.

## Files

| Path | Contents |
|---|---|
| `table1_reconstruction.csv` | Ten-model DTC reconstruction ranking with blind-test R², MAE, and parameter counts. |
| `table2_classification.csv` | Ten-model lithofacies classification ranking with accuracy, weighted F1, and parameter counts. |
| `table4_recon_with_depth_and_features.csv` | 118,291 depth-resolved rows containing well context, measured DTC, and GeoCfC predictions. |
| `source_data/classification/*.csv` | Per-sample lithofacies predictions used to verify model-level metrics and generate the classification figures. |

## Locked values

- GeoCfC reconstruction: R² = 0.8563, MAE = 7.51 μs/m, 103 K parameters.
- Informer reconstruction: R² = 0.8456, MAE = 7.95 μs/m, 603 K parameters.
- GeoCfC classification: accuracy = 0.7354, weighted F1 = 0.7500.
- Autoformer classification: accuracy = 0.7345, weighted F1 = 0.7546.

## Integrity checks

`python3 code/verify_release.py` performs the following checks from the repository root:

- recomputes GeoCfC R² and MAE from the depth-resolved reconstruction table;
- verifies that reconstruction and classification ranks are contiguous and correctly ordered;
- independently recomputes accuracy and weighted F1 for all ten classification models;
- verifies sample counts and contiguous sample IDs;
- when the separately downloaded `hidden_test.csv` is available, checks the released labels against the official FORCE 2020 row order.

## Usage boundaries

- The raw FORCE 2020 dataset is downloaded separately from Zenodo.
- Reconstruction depth curves are reported for GeoCfC; matching baseline depth-resolved predictions are not included.
- Runtime, GPU-memory, storage-footprint, and cross-basin claims are not part of the released result tables.
