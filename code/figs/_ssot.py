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
