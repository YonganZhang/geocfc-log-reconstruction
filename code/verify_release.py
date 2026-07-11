"""Verify the paper-aligned GeoCfC result release.

This script uses only released result files. When the separately downloaded
FORCE 2020 hidden test is available, it also verifies the reference-label row
alignment used by the classification figures.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


ROOT = Path(__file__).resolve().parents[1]
SSOT = ROOT / "results" / "_final_confirmed_20260705"
HIDDEN_TEST = (
    ROOT / "data" / "force2020_repo" / "lithology_competition" / "data" / "hidden_test.csv"
)
LABEL_COLUMN = "FORCE_2020_LITHOFACIES_LITHOLOGY"
CLASSIFICATION_FILES = {
    "GeoCfC (full model)": "GeoCfC.csv",
    "Autoformer": "Autoformer.csv",
    "Informer": "Informer.csv",
    "GeoCfC-T": "GeoCfC-T.csv",
    "GRU": "GRU.csv",
    "Transformer": "Transformer.csv",
    "BiLSTM": "BiLSTM.csv",
    "LNN (plain)": "LNN_plain.csv",
    "RNN": "RNN.csv",
    "LSTM": "LSTM.csv",
}
FOLD_PREDICTIONS = [
    SSOT / "source_data" / "geocfc_npz" / f"preds_recon_DTC_lnn_v3a_pro_fold{fold}.npz"
    for fold in range(3)
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def rounded_equal(actual: float, expected: float, digits: int) -> bool:
    return round(float(actual), digits) == round(float(expected), digits)


def verify_reconstruction() -> None:
    table = pd.read_csv(SSOT / "table1_reconstruction.csv")
    require(len(table) == 10, "table1 must contain ten models")
    require(table["rank"].tolist() == list(range(1, 11)), "table1 ranks must be 1..10")
    require(table["blind_r2"].is_monotonic_decreasing, "table1 must be sorted by blind R2")

    geocfc = table.iloc[0]
    require(geocfc["model"] == "GeoCfC (full model)", "GeoCfC must rank first in table1")
    require(rounded_equal(geocfc["blind_r2"], 0.8563, 4), "unexpected GeoCfC R2")
    require(rounded_equal(geocfc["mae"], 7.51, 2), "unexpected GeoCfC MAE")
    require(int(geocfc["params"]) == 103_000, "unexpected GeoCfC parameter count")

    depth = pd.read_csv(
        SSOT / "table4_recon_with_depth_and_features.csv",
        usecols=["DTC_true", "GeoCfC_pred"],
    )
    true = depth["DTC_true"].to_numpy(dtype=float)
    pred = depth["GeoCfC_pred"].to_numpy(dtype=float)
    r2 = 1.0 - np.mean((pred - true) ** 2) / np.var(true)
    mae = np.mean(np.abs(pred - true))
    require(len(depth) == 118_291, "table4 must contain 118,291 depth samples")
    require(rounded_equal(r2, geocfc["blind_r2"], 4), "table4 R2 does not match table1")
    require(rounded_equal(mae, geocfc["mae"], 2), "table4 MAE does not match table1")
    print(f"[ok] reconstruction: n={len(depth):,} R2={r2:.4f} MAE={mae:.2f}")

    folds = [np.load(path) for path in FOLD_PREDICTIONS]
    try:
        expected_keys = {
            "blind_pred_norm", "blind_y_norm", "lb_pred_norm", "lb_y_norm", "tgt_mean", "tgt_std"
        }
        for path, fold in zip(FOLD_PREDICTIONS, folds):
            require(set(fold.files) == expected_keys, f"unexpected arrays in {path.name}")
            require(len(fold["blind_pred_norm"]) == len(depth), f"sample mismatch in {path.name}")

        mu = float(folds[0]["tgt_mean"])
        sd = float(folds[0]["tgt_std"])
        for path, fold in zip(FOLD_PREDICTIONS[1:], folds[1:]):
            require(float(fold["tgt_mean"]) == mu, f"target mean mismatch in {path.name}")
            require(float(fold["tgt_std"]) == sd, f"target std mismatch in {path.name}")
            require(
                np.array_equal(fold["blind_y_norm"], folds[0]["blind_y_norm"]),
                f"reference order mismatch in {path.name}",
            )

        fold_mean = np.mean([fold["blind_pred_norm"] for fold in folds], axis=0) * sd + mu
        fold_true = folds[0]["blind_y_norm"] * sd + mu
        require(np.allclose(fold_true, true, atol=1e-5), "fold references do not match table4")
        require(np.allclose(fold_mean, pred, atol=1e-5), "fold mean does not match table4")
        print("[ok] reconstruction provenance: table4 equals the mean of 3 released fold predictions")
    finally:
        for fold in folds:
            fold.close()


def verify_classification() -> None:
    table = pd.read_csv(SSOT / "table2_classification.csv")
    require(len(table) == 10, "table2 must contain ten models")
    require(table["rank"].tolist() == list(range(1, 11)), "table2 ranks must be 1..10")
    require(table["accuracy"].is_monotonic_decreasing, "table2 must be sorted by accuracy")
    require(set(table["model"]) == set(CLASSIFICATION_FILES), "table2 model set is unexpected")

    predictions: dict[str, pd.DataFrame] = {}
    for row in table.itertuples(index=False):
        path = SSOT / "source_data" / "classification" / CLASSIFICATION_FILES[row.model]
        pred = pd.read_csv(path)
        predictions[row.model] = pred
        require(
            list(pred.columns) == ["sample_id", "true_label", "pred_label"],
            f"unexpected columns in {path.name}",
        )
        require(len(pred) == 122_397, f"unexpected sample count in {path.name}")
        require(
            np.array_equal(pred["sample_id"].to_numpy(), np.arange(len(pred))),
            f"sample_id order is not contiguous in {path.name}",
        )
        accuracy = float((pred["true_label"] == pred["pred_label"]).mean())
        weighted_f1 = float(f1_score(pred["true_label"], pred["pred_label"], average="weighted"))
        require(rounded_equal(accuracy, row.accuracy, 4), f"accuracy mismatch for {row.model}")
        require(rounded_equal(weighted_f1, row.f1_weighted, 4), f"F1 mismatch for {row.model}")

    geocfc = table.iloc[0]
    require(geocfc["model"] == "GeoCfC (full model)", "GeoCfC must rank first in table2")
    require(rounded_equal(geocfc["accuracy"], 0.7354, 4), "unexpected GeoCfC accuracy")
    require(rounded_equal(geocfc["f1_weighted"], 0.7500, 4), "unexpected GeoCfC F1")
    print("[ok] classification: 10 models x 122,397 samples; metrics match table2")

    if not HIDDEN_TEST.exists():
        print(f"[skip] official-label alignment: {HIDDEN_TEST} not found")
        return

    official = pd.read_csv(HIDDEN_TEST, sep=";", usecols=[LABEL_COLUMN])
    reference = predictions["GeoCfC (full model)"]["true_label"]
    require(len(official) == len(reference), "hidden_test row count does not match predictions")
    require(
        np.array_equal(official[LABEL_COLUMN].to_numpy(), reference.to_numpy()),
        "released true labels do not match hidden_test row order",
    )
    print("[ok] official-label alignment: 0 row-order mismatches")


def main() -> None:
    verify_reconstruction()
    verify_classification()
    print("[ok] GeoCfC release evidence is internally consistent")


if __name__ == "__main__":
    main()
