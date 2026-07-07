"""Bestagini 特征增强(SEG 2016 经典招,冠军方案用)。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dataio import DROP_COLS_WINNER, TARGET_COL, map_labels


def _augment_window(X: np.ndarray, n_neig: int) -> np.ndarray:
    n_row, n_feat = X.shape
    X_pad = np.vstack([np.zeros((n_neig, n_feat)), X, np.zeros((n_neig, n_feat))])
    out = np.zeros((n_row, n_feat * (2 * n_neig + 1)))
    for r in range(n_row):
        row = []
        for c in range(-n_neig, n_neig + 1):
            row.append(X_pad[r + n_neig + c])
        out[r] = np.hstack(row)
    return out


def _augment_gradient(X: np.ndarray, depth: np.ndarray) -> np.ndarray:
    d_diff = np.diff(depth).reshape(-1, 1)
    d_diff[d_diff == 0] = 1e-3
    X_diff = np.diff(X, axis=0)
    X_grad = X_diff / d_diff
    return np.vstack([X_grad, np.zeros((1, X_grad.shape[1]))])


def augment_features(X: np.ndarray, well: np.ndarray, depth: np.ndarray, n_neig: int = 1) -> np.ndarray:
    n_feat = X.shape[1]
    out = np.zeros((X.shape[0], n_feat * (2 * n_neig + 2)))
    for w in np.unique(well):
        idx = np.where(well == w)[0]
        win = _augment_window(X[idx], n_neig)
        grd = _augment_gradient(X[idx], depth[idx])
        out[idx] = np.concatenate([win, grd], axis=1)
    return out


def prepare_xgb(train_df: pd.DataFrame, *test_dfs: pd.DataFrame, n_neig: int = 1):
    """冠军预处理:train + 多个 test 合并 encode → 切回 → 每段独立 Bestagini 增强。

    返回 (X_train, y_train, [X_test_i, y_test_i, ...]).
    """
    parts = [("train", train_df)] + [(f"test{i}", d) for i, d in enumerate(test_dfs)]
    sizes = [len(d) for _, d in parts]
    df_all = pd.concat([d for _, d in parts], ignore_index=True)

    well_all = df_all["WELL"].values.copy()
    depth_all = df_all["DEPTH_MD"].values.copy()

    for c in DROP_COLS_WINNER:
        if c in df_all.columns:
            df_all = df_all.drop(columns=c)

    for c in ("GROUP", "FORMATION", "WELL"):
        if c in df_all.columns:
            df_all[c + "_encoded"] = df_all[c].astype("category").cat.codes
    df_all = df_all.drop(columns=[c for c in ("WELL", "GROUP", "FORMATION") if c in df_all.columns])

    y_raw = df_all[TARGET_COL].values if TARGET_COL in df_all.columns else None
    if TARGET_COL in df_all.columns:
        df_all = df_all.drop(columns=[TARGET_COL])

    df_all = df_all.replace([np.inf, -np.inf], -999).fillna(-999)
    X_all = df_all.values.astype(np.float32)

    out = []
    cursor = 0
    for (_, _), n in zip(parts, sizes):
        sl = slice(cursor, cursor + n)
        X_seg = augment_features(X_all[sl], well_all[sl], depth_all[sl], n_neig=n_neig)
        y_seg = map_labels(y_raw[sl]) if y_raw is not None else None
        out.append((X_seg, y_seg))
        cursor += n

    X_train, y_train = out[0]
    rest = []
    for X_seg, y_seg in out[1:]:
        rest.extend([X_seg, y_seg])
    return X_train, y_train, rest, well_all[:sizes[0]]
