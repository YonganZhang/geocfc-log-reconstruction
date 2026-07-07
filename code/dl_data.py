"""DL 模型用的滑窗 Dataset。

按井切,DEPTH_MD 升序,每井独立做 z-score(用 train 全局均值/方差),
然后 stride=1 抽长度 seq_len 的窗口,标签 = 窗口中心点的岩相(同井不跨)。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .dataio import DROP_COLS_WINNER, TARGET_COL, map_labels

NUM_COLS = [
    "DEPTH_MD", "X_LOC", "Y_LOC", "Z_LOC",
    "CALI", "RSHA", "RMED", "RDEP", "RHOB", "GR",
    "NPHI", "PEF", "DTC", "SP", "BS", "ROP", "DCAL", "DRHO", "MUDWEIGHT", "RMIC",
]
CAT_COLS = ["GROUP", "FORMATION", "WELL"]  # B3 修复:用 embedding


def _build_cat_vocab(df_all: pd.DataFrame) -> dict:
    """每个类别列建索引词表(0 留给 unknown)。"""
    vocabs = {}
    for c in CAT_COLS:
        uniques = df_all[c].astype("string").fillna("__nan__").unique()
        vocabs[c] = {v: i + 1 for i, v in enumerate(uniques)}  # 0 = unknown
    return vocabs


def _encode_cats(df: pd.DataFrame, vocabs: dict) -> np.ndarray:
    out = np.zeros((len(df), len(CAT_COLS)), dtype=np.int64)
    for j, c in enumerate(CAT_COLS):
        s = df[c].astype("string").fillna("__nan__")
        out[:, j] = s.map(vocabs[c]).fillna(0).astype(np.int64).values
    return out


def build_well_arrays(df: pd.DataFrame, vocabs: dict,
                       mean: np.ndarray | None = None, std: np.ndarray | None = None):
    """返回 list[(X_num, X_cat, mask, ts, y_or_None, well_id)]。
    ts: 每行相对上一行的 DEPTH_MD 间隔(用于 CfC v3a/v3d timespans)。"""
    out = []
    for well, g in df.groupby("WELL", sort=False):
        g = g.sort_values("DEPTH_MD").reset_index(drop=True)
        raw = g[NUM_COLS].replace([np.inf, -np.inf], np.nan)
        mask = (~raw.isna()).values.astype(np.float32)
        X_num = raw.fillna(0.0).values.astype(np.float32)
        if mean is not None:
            X_num = (X_num - mean) / (std + 1e-6)
            X_num = X_num * mask
        X_cat = _encode_cats(g, vocabs)
        depth = g["DEPTH_MD"].values.astype(np.float32)
        ts = np.concatenate([[1.0], np.diff(depth)]).astype(np.float32)
        ts = np.clip(ts, 1e-3, 10.0)  # 防 0 / 防爆
        if TARGET_COL in g.columns:
            y = map_labels(g[TARGET_COL].values).astype(np.int64)
        else:
            y = None
        out.append((X_num, X_cat, mask, ts, y, well))
    return out


def prepare_dl(train_df: pd.DataFrame, *test_dfs: pd.DataFrame, augment: bool = False):
    """B1 修复:mean/std 只在非缺失值上算,缺失位置归零并显式 mask。
    B3 修复:GROUP/FORMATION/WELL 作为类别 ID,留给 embedding。
    augment=True 时加一阶梯度(沿深度)。"""
    sizes = [len(d) for d in (train_df, *test_dfs)]
    df_all = pd.concat([train_df, *test_dfs], ignore_index=True)
    vocabs = _build_cat_vocab(df_all)

    train_seg = df_all.iloc[: sizes[0]]
    raw_train = train_seg[NUM_COLS].replace([np.inf, -np.inf], np.nan)
    # 只在非 NaN 上算 mean/std → 不被 -999 污染
    mean = raw_train.mean(skipna=True).values.astype(np.float32)
    std = raw_train.std(skipna=True).values.astype(np.float32)

    splits = []
    cur = 0
    for n in sizes:
        splits.append(df_all.iloc[cur:cur + n])
        cur += n
    arrays = [build_well_arrays(s, vocabs, mean, std) for s in splits]
    cat_sizes = [len(vocabs[c]) + 1 for c in CAT_COLS]  # +1 for unknown=0

    if augment:
        arrays = [_apply_gradient(wells) for wells in arrays]
    return arrays, cat_sizes


def _apply_gradient(wells):
    """每井 (X_num,X_cat,mask,ts,y,wn) → 给数值列加一阶梯度,2F。"""
    out = []
    for X_num, X_cat, mask, ts, y, wn in wells:
        diff = np.diff(X_num, axis=0)
        diff = np.vstack([diff, np.zeros((1, X_num.shape[1]), dtype=np.float32)])
        X2 = np.concatenate([X_num, diff.astype(np.float32)], axis=1)
        mask2 = np.concatenate([mask, mask], axis=1)
        out.append((X2, X_cat, mask2, ts, y, wn))
    return out


class WellWindowDataset(Dataset):
    """每井所有可能中心位置 → (X_num, X_cat, mask, ts) 窗口 + 中心点标签。"""

    def __init__(self, wells, seq_len: int = 64):
        self.seq_len = seq_len; self.half = seq_len // 2
        self._X, self._C, self._M, self._T = [], [], [], []
        self.idx = []
        for X_num, X_cat, mask, ts, y, wn in wells:
            n = len(X_num)
            pad_X = np.vstack([np.zeros((self.half, X_num.shape[1]), dtype=np.float32), X_num,
                                np.zeros((self.half, X_num.shape[1]), dtype=np.float32)])
            pad_C = np.vstack([np.zeros((self.half, X_cat.shape[1]), dtype=np.int64), X_cat,
                                np.zeros((self.half, X_cat.shape[1]), dtype=np.int64)])
            pad_M = np.vstack([np.zeros((self.half, mask.shape[1]), dtype=np.float32), mask,
                                np.zeros((self.half, mask.shape[1]), dtype=np.float32)])
            pad_T = np.concatenate([np.ones(self.half, dtype=np.float32), ts.astype(np.float32),
                                     np.ones(self.half, dtype=np.float32)])
            self._X.append(pad_X); self._C.append(pad_C); self._M.append(pad_M); self._T.append(pad_T)
            aid = len(self._X) - 1
            for c in range(n):
                self.idx.append((aid, c, int(y[c]) if y is not None else -1))

    def __len__(self): return len(self.idx)

    def __getitem__(self, i):
        aid, c, label = self.idx[i]
        s = slice(c, c + 2 * self.half)
        return (torch.from_numpy(self._X[aid][s]),
                torch.from_numpy(self._C[aid][s]),
                torch.from_numpy(self._M[aid][s]),
                torch.from_numpy(self._T[aid][s]),
                label)


@dataclass
class DLBundle:
    train_wells: list
    blind_wells: list
    leaderboard_wells: list
    feat_dim: int
    n_classes: int = 12
