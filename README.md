# GeoCfC Log Reconstruction

Official code and reproducibility materials for:

**GeoCfC: A Compact Continuous-Time Network for Log Reconstruction**

GeoCfC is a compact Liquid Neural Network based on Closed-Form Continuous-Time (CfC) cells for compressional-slowness (DTC) reconstruction on the public FORCE 2020 well-log benchmark. The model combines a mask-aware input adapter, stratigraphic embeddings, depth-interval information, a local convolutional front end, a bidirectional continuous-time backbone, and attention-based reservoir-context pooling.

## Main results

| Task | GeoCfC | Next reported baseline |
|---|---:|---:|
| DTC reconstruction | R² = 0.8563, MAE = 7.51 μs/m | Informer: R² = 0.8456, MAE = 7.95 μs/m |
| Lithofacies classification | accuracy = 0.7354, weighted F1 = 0.7500 | Autoformer: accuracy = 0.7345, weighted F1 = 0.7546 |

GeoCfC uses 103 K trainable parameters, approximately 17% of the parameter count of the strongest attention baselines. The auxiliary classification result is interpreted conservatively: GeoCfC ranks first by blind-test accuracy, while Autoformer has a slightly higher weighted F1.

## Repository contents

- `code/`: deep-learning models, training entrypoints, metrics, result verification, and manuscript figure scripts.
- `results/_final_confirmed_20260705/table1_reconstruction.csv`: ten-model DTC reconstruction results.
- `results/_final_confirmed_20260705/table2_classification.csv`: ten-model lithofacies classification results.
- `results/_final_confirmed_20260705/table4_recon_with_depth_and_features.csv`: GeoCfC depth-resolved DTC predictions.
- `results/_final_confirmed_20260705/source_data/classification/`: per-sample classification predictions used by the classification figures.
- `figures/`: the current manuscript figures, the FORCE 2020 map asset, and the editable Figure 1 source.

## Dataset

The FORCE 2020 well-log dataset is publicly available from Zenodo:

https://doi.org/10.5281/zenodo.4351156

Place the downloaded competition files under:

```text
data/force2020_repo/lithology_competition/data/
```

The training workflow expects `train.csv`, `hidden_test.csv`, `leaderboard_test_features.csv`, `leaderboard_test_target.csv`, and `penalty_matrix.npy`. The FORCE 2020 dataset is distributed separately and is not duplicated in this repository.

## Installation

For result verification and figure reproduction:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-figures.txt
```

For model training, install a PyTorch build suitable for the local CUDA or CPU environment and then install the full requirements:

```bash
python3 -m pip install -r requirements.txt
```

## Verify the released results

```bash
python3 code/verify_release.py
```

The verifier recomputes the released reconstruction metrics, checks the ten-model result-table ordering, and independently recalculates classification accuracy and weighted F1 from the per-sample predictions. If `hidden_test.csv` is present, it also verifies alignment with the official FORCE 2020 blind-test labels.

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

Figure 1 is provided as a publication asset and editable PPTX. Figures 2–8 are generated from the released result data. The historical filename `figS3_confusion` is retained for LaTeX compatibility; it appears as Figure 5 in the current manuscript. See `figures/README.md` for the complete mapping.

## Training entrypoints

```bash
python3 -m code.train_recon --help
python3 -m code.train_dl --help
```

Training and evaluation use the FORCE 2020 files listed above. The public model names and reported values are defined by the released manuscript tables.

## Scope

The current study covers FORCE 2020, DTC reconstruction, and an auxiliary lithofacies classification task. Runtime, GPU-memory, storage-footprint, baseline depth-curve, and cross-basin claims are outside the reported evidence scope.

## License

Repository code is released under the MIT License. The FORCE 2020 dataset remains subject to its Zenodo license.
