"""FORCE 2020 官方 penalty score + 辅助指标。"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def penalty_score(y_true: np.ndarray, y_pred: np.ndarray, A: np.ndarray) -> float:
    """官方:score = -mean(A[y_true, y_pred]),越接近 0 越好。"""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return float(-np.mean(A[y_true, y_pred]))


def all_metrics(y_true: np.ndarray, y_pred: np.ndarray, A: np.ndarray) -> dict:
    return {
        "penalty": penalty_score(y_true, y_pred, A),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
