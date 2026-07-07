# GeoCfC Log Reconstruction

This repository contains the reproducibility materials for:

**GeoCfC: A Compact Continuous-Time Network for Log Reconstruction**

GeoCfC is a compact Closed-Form Continuous-Time neural network for sonic-log reconstruction on the public FORCE 2020 well-log benchmark. The paper focuses on parameter-efficient DTC reconstruction for petroleum workflows where missing logs must be reconstructed under practical constraints such as legacy wells, remote assets, limited training wells, and constrained deployment environments.

## What Is Included

- `code/`: training, evaluation, model, metric, and figure-generation scripts.
- `results/_final_confirmed_20260705/`: confirmed source-of-truth result tables used by the corrected manuscript.
- `results/_final_confirmed_20260705/table1_reconstruction.csv`: DTC reconstruction ranking, metrics, and parameter counts.
- `results/_final_confirmed_20260705/table2_classification.csv`: auxiliary lithofacies classification ranking and parameter counts.
- `results/_final_confirmed_20260705/table4_recon_with_depth_and_features.csv`: GeoCfC per-depth DTC predictions with depth and selected input logs.

The repository deliberately excludes deprecated intermediate reports, legacy prediction files, and unsupported resource-ratio claims.

## Dataset

The FORCE 2020 well-log dataset is publicly available from Zenodo:

https://doi.org/10.5281/zenodo.4351156

The training code expects the downloaded FORCE 2020 files under:

```text
data/force2020_repo/lithology_competition/data/
```

Required files include `train.csv`, `hidden_test.csv`, `leaderboard_test_features.csv`, `leaderboard_test_target.csv`, and `penalty_matrix.npy`.

## Confirmed Results

The corrected manuscript uses only the confirmed tables in `results/_final_confirmed_20260705/`.

Key locked values:

- GeoCfC reconstruction: `R2 = 0.8563`, `MAE = 7.51 us/m`.
- Informer reconstruction: `R2 = 0.8456`, `MAE = 7.95 us/m`.
- GeoCfC parameter count: `103 K`.
- Informer, Autoformer, Transformer parameter counts: `603 K`, `605 K`, and `601 K`.
- GeoCfC auxiliary classification accuracy: `0.7050`.

Unsupported runtime, GPU-memory, and disk-footprint ratios are not reported in the corrected paper.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The deep-learning scripts require PyTorch and `ncps`. Install a PyTorch build appropriate for your CUDA or CPU environment before running training on new data.

## Regenerate Figures From Confirmed Tables

The figure scripts read the confirmed tables and write outputs to `figures/`.

```bash
mkdir -p figures
python3 code/figs/fig3_pareto.py
python3 code/figs/fig4_recon_curves.py
python3 code/figs/fig5_per_group.py
python3 code/figs/fig6_dissociation.py
python3 code/figs/fig7_engineering.py
python3 code/figs/figS3_confusion.py
```

## Train Models

Example reconstruction run:

```bash
python3 -m code.train_recon lnn_ultra --target DTC --seq-len 64 --epochs 12 --lr 1e-3 --batch-size 512
```

Example auxiliary classification run:

```bash
python3 -m code.train_dl lnn_ultra --seq-len 64 --epochs 10 --lr 1e-3 --batch-size 512
```

Training requires the FORCE 2020 dataset files described above. The confirmed manuscript numbers should be read from the locked source-of-truth tables rather than from deprecated legacy reports.

## License

Code is released under the MIT License. The FORCE 2020 dataset is distributed separately under its own Zenodo license.
