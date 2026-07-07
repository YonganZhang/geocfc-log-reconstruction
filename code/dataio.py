"""FORCE 2020 数据加载 + 标签映射。

train.csv (98 wells) / hidden_test.csv (10 blind wells, with labels) /
leaderboard_test_features.csv + leaderboard_test_target.csv (10 open wells).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "force2020_repo" / "lithology_competition" / "data"

LITHOLOGY_NUMBERS = {
    30000: 0, 65030: 1, 65000: 2, 80000: 3, 74000: 4, 70000: 5,
    70032: 6, 88000: 7, 86000: 8, 99000: 9, 90000: 10, 93000: 11,
}
N_CLASSES = len(LITHOLOGY_NUMBERS)
INV_LITHOLOGY_NUMBERS = {v: k for k, v in LITHOLOGY_NUMBERS.items()}

# 冠军方案删的稀缺列
DROP_COLS_WINNER = ["FORCE_2020_LITHOFACIES_CONFIDENCE", "SGR", "DTS", "RXO", "ROPA"]

TARGET_COL = "FORCE_2020_LITHOFACIES_LITHOLOGY"


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";")


def load_train() -> pd.DataFrame:
    return _read(DATA_DIR / "train.csv")


def load_blind() -> pd.DataFrame:
    """hidden_test.csv —— 真正的盲测,有 label,是冠军榜对齐用的。"""
    return _read(DATA_DIR / "hidden_test.csv")


def load_leaderboard() -> pd.DataFrame:
    """open leaderboard test —— features + target 按 WELL+DEPTH_MD 对齐。"""
    feat = _read(DATA_DIR / "leaderboard_test_features.csv")
    tgt = _read(DATA_DIR / "leaderboard_test_target.csv")
    merged = feat.merge(tgt, on=["WELL", "DEPTH_MD"], how="left")
    assert merged[TARGET_COL].notna().all(), "leaderboard target merge 有缺失"
    merged["FORCE_2020_LITHOFACIES_CONFIDENCE"] = 1.0
    return merged


def load_penalty_matrix() -> np.ndarray:
    return np.load(DATA_DIR / "penalty_matrix.npy")


def map_labels(y: pd.Series | np.ndarray) -> np.ndarray:
    return np.vectorize(LITHOLOGY_NUMBERS.get)(np.asarray(y))


def unmap_labels(y: np.ndarray) -> np.ndarray:
    return np.vectorize(INV_LITHOLOGY_NUMBERS.get)(np.asarray(y))


if __name__ == "__main__":
    tr = load_train()
    bl = load_blind()
    lb = load_leaderboard()
    A = load_penalty_matrix()
    print(f"train: {tr.shape}, wells={tr['WELL'].nunique()}")
    print(f"blind: {bl.shape}, wells={bl['WELL'].nunique()}")
    print(f"leaderboard: {lb.shape}, wells={lb['WELL'].nunique()}")
    print(f"penalty matrix: {A.shape}, range=[{A.min()}, {A.max()}]")
    print(f"train label dist:\n{tr[TARGET_COL].value_counts().sort_index()}")
