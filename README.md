# GeoCfC Log Reconstruction

Reproducibility materials for:

**GeoCfC: A Compact Continuous-Time Network for Log Reconstruction**

GeoCfC is a compact Closed-Form Continuous-Time neural network for sonic-log reconstruction on the public FORCE 2020 well-log benchmark. The current paper-aligned release covers DTC reconstruction and the bounded auxiliary lithofacies-classification experiment.

## Paper-aligned results

All reported values come from the confirmed source-of-truth files under `results/_final_confirmed_20260705/`.

| Task | GeoCfC result | Closest reported baseline |
|---|---:|---:|
| DTC reconstruction | R² = 0.8563, MAE = 7.51 μs/m | Informer: R² = 0.8456, MAE = 7.95 μs/m |
| Lithofacies classification | accuracy = 0.7354, weighted F1 = 0.7500 | Autoformer: accuracy = 0.7345, weighted F1 = 0.7546 |

The manuscript table reports 103 K parameters for a GeoCfC member. The classification advantage is deliberately described as narrow: GeoCfC ranks first by blind-test accuracy, while Autoformer has a slightly higher weighted F1.

## Reproducibility scope and provenance

This release distinguishes evidence reproduction from end-to-end retraining:

- **Evidence and figure reproduction is verified.** The released tables, depth-resolved predictions, per-sample classification predictions, and figure scripts reproduce the locked manuscript values and figures.
- **The locked DTC prediction is fold-averaged evidence.** `table4_recon_with_depth_and_features.csv` is the arithmetic mean of the three released `lnn_v3a` fold-prediction files under `source_data/geocfc_npz/`. Each fold member has approximately 103 K parameters; deploying all three members together has three times the per-member parameter footprint.
- **An exact single-checkpoint retraining claim is not made.** No single checkpoint is released that independently yields the fold-averaged `R² = 0.8563`. The training files are research entrypoints for the model family, not a guarantee that a fresh run will reproduce every locked table value.
- **Model names must not be treated as parameter aliases.** With the released code and the FORCE category vocabulary, `lnn_v3a` instantiates at 103,417 reconstruction parameters, whereas the deeper two-layer bidirectional `lnn_ultra` research variant instantiates at 509,662. Use the audit command below instead of inferring size from a label.

## Repository contents

- `code/`: training, evaluation, model, metric, verification, and figure-generation scripts.
- `results/_final_confirmed_20260705/table1_reconstruction.csv`: ten-model DTC reconstruction ranking.
- `results/_final_confirmed_20260705/table2_classification.csv`: ten-model classification ranking with accuracy and weighted F1.
- `results/_final_confirmed_20260705/table4_recon_with_depth_and_features.csv`: 118,291 GeoCfC depth-resolved DTC predictions.
- `results/_final_confirmed_20260705/source_data/geocfc_npz/`: the three fold-prediction files from which the released DTC curve is averaged.
- `results/_final_confirmed_20260705/source_data/classification/`: per-sample predictions for all ten classification models, 122,397 samples per model.
- `figures/`: the current manuscript figures and the map/editable assets required by the figure workflow.

Deprecated reports, unsupported runtime or memory ratios, obsolete internal variant labels, and unregistered baseline depth curves are intentionally excluded.

## Dataset

The FORCE 2020 well-log dataset is available from Zenodo:

https://doi.org/10.5281/zenodo.4351156

Place the downloaded competition files under:

```text
data/force2020_repo/lithology_competition/data/
```

The full training workflow expects `train.csv`, `hidden_test.csv`, `leaderboard_test_features.csv`, `leaderboard_test_target.csv`, and `penalty_matrix.npy`. Figure 4 and the confusion-matrix figure require `hidden_test.csv`; the FORCE dataset itself is not redistributed in this repository.

## Installation

For figure reproduction and consistency checks:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-figures.txt
```

For model training, install a PyTorch build suitable for the local CUDA or CPU environment, then install the full requirements:

```bash
python3 -m pip install -r requirements.txt
```

## Verify the released evidence

```bash
python3 code/verify_release.py
```

The check recomputes the locked reconstruction metrics, independently reconstructs the released DTC curve from the three fold-prediction files, and checks all ten classification accuracies and weighted-F1 values, rank ordering, sample counts, and sample IDs. If `hidden_test.csv` is present, it also verifies the released reference labels against the official blind-test row order.

## Regenerate the manuscript figures

```bash
python3 code/figs/fig2_reconstruction_context.py
python3 code/figs/fig3_pareto.py
python3 code/figs/fig4_facies_classification.py
python3 code/figs/figS3_confusion.py
python3 code/figs/fig5_per_group.py
python3 code/figs/fig6_dissociation.py
python3 code/figs/fig7_engineering.py
```

Figure 1 is provided as the curated PNG plus an editable PPTX. Figures 2–8 are generated from the released evidence. The historical filename `figS3_confusion` is retained for compatibility, although this figure appears as Figure 5 in the current manuscript and shifts the later displayed figure numbers accordingly. See `figures/README.md` for the mapping.

## Audit model parameter counts

After installing the full requirements and placing the FORCE 2020 files at the documented location, run:

```bash
python3 code/audit_model_params.py
```

This builds the model variants with the dataset's actual category vocabulary and reports their trainable parameter counts.

## Research training entrypoints

These commands start new experiments; they are not an exact-checkpoint reproduction of the locked fold-averaged result.

Example reconstruction run:

```bash
python3 -m code.train_recon --model lnn_v3a --target DTC --seq-len 64 --epochs 12 --lr 1e-3 --batch-size 512
```

Example auxiliary classification run:

```bash
python3 -m code.train_dl --model lnn_v3a --seq-len 64 --epochs 10 --lr 1e-3 --batch-size 512
```

Training requires the FORCE 2020 files listed above. Manuscript values should be read from the confirmed tables, not from deprecated intermediate reports.

## License

Repository code is released under the MIT License. The FORCE 2020 dataset is distributed separately under its Zenodo license.
