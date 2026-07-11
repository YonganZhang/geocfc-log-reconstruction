"""SSOT readers for GeoCfC paper figures.

All figure scripts in this directory should derive numbers from
results/_final_confirmed_20260705 rather than hard-coded legacy tables.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SSOT = ROOT / "results" / "_final_confirmed_20260705"
FIGURES = ROOT / "figures"


DISPLAY_NAME = {
    "GeoCfC (full model)": "GeoCfC",
    "LNN (plain)": "LNN plain",
}


def display_name(name: str) -> str:
    return DISPLAY_NAME.get(name, name)


def table1() -> pd.DataFrame:
    df = pd.read_csv(SSOT / "table1_reconstruction.csv")
    df["display"] = df["model"].map(display_name)
    df["params_k"] = df["params"] / 1000.0
    return df


def table2() -> pd.DataFrame:
    df = pd.read_csv(SSOT / "table2_classification.csv")
    df["display"] = df["model"].map(display_name)
    df["params_k"] = df["params"] / 1000.0
    return df


def table4(usecols=None) -> pd.DataFrame:
    return pd.read_csv(SSOT / "table4_recon_with_depth_and_features.csv", usecols=usecols)


def r2_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = np.mean((y_pred - y_true) ** 2)
    var = np.var(y_true)
    return float(1 - mse / max(var, 1e-12))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float))))


def group_metrics() -> pd.DataFrame:
    df = table4(usecols=["GROUP", "DTC_true", "GeoCfC_pred"])
    rows = []
    for group, g in df.groupby("GROUP", sort=False):
        rows.append({
            "GROUP": group,
            "n": len(g),
            "r2": r2_score(g["DTC_true"], g["GeoCfC_pred"]),
            "mae": mae(g["DTC_true"], g["GeoCfC_pred"]),
        })
    out = pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
    return out


def choose_recon_well() -> str:
    df = table4(usecols=["WELL", "DTC_true"])
    stats = df.groupby("WELL")["DTC_true"].agg(["count", "std"]).reset_index()
    stats["score"] = stats["count"] * stats["std"]
    return str(stats.sort_values("score", ascending=False).iloc[0]["WELL"])


# ---------------------------------------------------------------------------
# Classification: per-sample predictions (registered 2026-07-08)
# ---------------------------------------------------------------------------

HIDDEN_TEST = (
    ROOT / "data" / "force2020_repo" / "lithology_competition" / "data" / "hidden_test.csv"
)

# Canonical FORCE 2020 lithofacies code map (11 classes present in the
# confirmed blind-test set). The older fig4 script's local copy of this map
# was missing 88000 (Halite); this is the single source of truth going forward.
FORCE_LITHOFACIES = {
    30000: "Sandstone",
    65030: "Sand/shale",
    65000: "Shale",
    80000: "Marl",
    74000: "Dolomite",
    70000: "Limestone",
    70032: "Chalk",
    86000: "Anhydrite",
    88000: "Halite",
    90000: "Coal",
    99000: "Tuff",
    93000: "Basement",
}

# table2's "model" column values -> source_data/classification/<file>.csv stem
CLS_PRED_FILE = {
    "GeoCfC (full model)": "GeoCfC",
    "Autoformer": "Autoformer",
    "Informer": "Informer",
    "GeoCfC-T": "GeoCfC-T",
    "GRU": "GRU",
    "Transformer": "Transformer",
    "BiLSTM": "BiLSTM",
    "LNN (plain)": "LNN_plain",
    "RNN": "RNN",
    "LSTM": "LSTM",
}


def hidden_test(usecols=None) -> pd.DataFrame:
    df = pd.read_csv(HIDDEN_TEST, sep=";", usecols=usecols)
    return df


def classification_predictions(
    model: str = "GeoCfC (full model)", extra_cols: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Per-sample predictions for one model, joined with WELL/DEPTH_MD/GROUP
    (plus any extra hidden_test.csv columns requested, e.g. log curves).

    `sample_id` in source_data/classification/<model>.csv is the 0-indexed row
    order of hidden_test.csv (verified 2026-07-08: row-order cross-check
    against FORCE_2020_LITHOFACIES_LITHOLOGY, 0 mismatches; independent
    accuracy recompute matches table2_classification.csv exactly).
    """
    stem = CLS_PRED_FILE[model]
    preds = pd.read_csv(SSOT / "source_data" / "classification" / f"{stem}.csv")
    cols = ["WELL", "DEPTH_MD", "GROUP", *extra_cols]
    meta = hidden_test(usecols=list(dict.fromkeys(cols)))
    meta = meta.reset_index().rename(columns={"index": "sample_id"})
    df = preds.merge(meta, on="sample_id", how="left")
    df["true_name"] = df["true_label"].map(FORCE_LITHOFACIES)
    df["pred_name"] = df["pred_label"].map(FORCE_LITHOFACIES)
    return df


def choose_cls_well(min_samples: int = 200, window: float = 1000.0) -> tuple[str, float, float]:
    """Pick a blind-test well/depth window with strong lithology diversity.

    Mirrors choose_recon_well()'s "representative evidence well" role but for
    the classification task, restricted to hidden_test.csv wells because only
    those rows have registered per-sample predictions.
    """
    meta = hidden_test(usecols=["WELL", "DEPTH_MD", "FORCE_2020_LITHOFACIES_LITHOLOGY"])
    best = None
    for well, w in meta.groupby("WELL"):
        w = w.sort_values("DEPTH_MD")
        lo, hi = w["DEPTH_MD"].min(), w["DEPTH_MD"].max()
        if hi - lo < window:
            continue
        for start in np.arange(lo, hi - window, 50.0):
            seg = w[(w["DEPTH_MD"] >= start) & (w["DEPTH_MD"] < start + window)]
            if len(seg) < min_samples:
                continue
            nun = seg["FORCE_2020_LITHOFACIES_LITHOLOGY"].nunique()
            score = (nun, len(seg))
            if best is None or score > best[0]:
                best = (score, str(well), float(start))
    _, well, start = best
    return well, start, start + window
