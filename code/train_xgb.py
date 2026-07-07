"""复现 FORCE 2020 冠军 Olawale 的 XGBoost 方案。

Olawale 原版用 10-fold StratifiedKFold(随机 shuffle),proba 平均。
本脚本默认 10-fold,可调成 well-aware fold 做 sanity check。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from .dataio import load_train, load_blind, load_leaderboard, load_penalty_matrix, N_CLASSES
from .features import prepare_xgb
from .metric import all_metrics

REPORT_DIR = Path(__file__).resolve().parents[1] / "results"
REPORT_DIR.mkdir(exist_ok=True)


def run(n_splits: int = 10, n_estimators: int = 100, max_depth: int = 10,
         lr: float = 0.1, reg_lambda: float = 1500.0, seed: int = 50,
         tree_method: str = "hist", device: str = "cuda", quick: bool = False):
    t0 = time.time()
    print("[*] loading data …")
    train_df = load_train()
    blind_df = load_blind()
    lb_df = load_leaderboard()
    A = load_penalty_matrix()

    if quick:
        wells = train_df["WELL"].unique()[:20]
        train_df = train_df[train_df["WELL"].isin(wells)].reset_index(drop=True)
        print(f"    quick mode: {len(wells)} wells, {len(train_df)} rows")

    print(f"    train={train_df.shape}, blind={blind_df.shape}, leaderboard={lb_df.shape}")

    print("[*] feature engineering (Bestagini window + gradient) …")
    X_tr, y_tr, rest, _ = prepare_xgb(train_df, blind_df, lb_df, n_neig=1)
    X_blind, y_blind = rest[0], rest[1]
    X_lb, y_lb = rest[2], rest[3]
    print(f"    X_tr={X_tr.shape}, X_blind={X_blind.shape}, X_lb={X_lb.shape}")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    proba_blind = np.zeros((len(X_blind), N_CLASSES), dtype=np.float64)
    proba_lb = np.zeros((len(X_lb), N_CLASSES), dtype=np.float64)
    fold_metrics = []

    for i, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y_tr), 1):
        print(f"[fold {i}/{n_splits}] train={len(tr_idx)} val={len(va_idx)}")
        model = XGBClassifier(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=lr,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=reg_lambda,
            objective="multi:softprob", booster="gbtree",
            eval_metric="mlogloss", random_state=seed + i,
            tree_method=tree_method, device=device, early_stopping_rounds=20,
        )
        model.fit(X_tr[tr_idx], y_tr[tr_idx], eval_set=[(X_tr[va_idx], y_tr[va_idx])], verbose=False)
        va_pred = model.predict(X_tr[va_idx])
        fm = all_metrics(y_tr[va_idx], va_pred, A)
        fm["fold"] = i
        fold_metrics.append(fm)
        print(f"    val penalty={fm['penalty']:.4f} acc={fm['accuracy']:.4f} f1={fm['f1_weighted']:.4f}")
        proba_blind += model.predict_proba(X_blind)
        proba_lb += model.predict_proba(X_lb)

    proba_blind /= n_splits
    proba_lb /= n_splits
    pred_blind = proba_blind.argmax(axis=1)
    pred_lb = proba_lb.argmax(axis=1)

    blind_m = all_metrics(y_blind, pred_blind, A)
    lb_m = all_metrics(y_lb, pred_lb, A)

    duration = time.time() - t0
    print()
    print("=" * 60)
    print(f"XGBoost 冠军复现 — 用时 {duration/60:.1f} min")
    print("=" * 60)
    print(f"Blind  (hidden_test): penalty={blind_m['penalty']:.4f}  acc={blind_m['accuracy']:.4f}  f1={blind_m['f1_weighted']:.4f}")
    print(f"Open   (leaderboard): penalty={lb_m['penalty']:.4f}  acc={lb_m['accuracy']:.4f}  f1={lb_m['f1_weighted']:.4f}")
    print(f"Champion blind score reference: ~-0.5118")

    report = {
        "model": "xgboost_olawale",
        "config": {
            "n_splits": n_splits, "n_estimators": n_estimators, "max_depth": max_depth,
            "lr": lr, "reg_lambda": reg_lambda, "seed": seed,
            "tree_method": tree_method, "device": device, "quick": quick,
        },
        "shapes": {"train": X_tr.shape, "blind": X_blind.shape, "leaderboard": X_lb.shape},
        "fold_val": fold_metrics,
        "blind": blind_m,
        "leaderboard": lb_m,
        "champion_blind_reference": -0.5118,
        "duration_min": duration / 60,
    }
    out = REPORT_DIR / "xgb_olawale_report.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[saved] {out}")
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-splits", type=int, default=10)
    p.add_argument("--n-estimators", type=int, default=100)
    p.add_argument("--max-depth", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--reg-lambda", type=float, default=1500.0)
    p.add_argument("--tree-method", default="hist")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=50)
    p.add_argument("--quick", action="store_true", help="少量 well 快速 smoke test")
    args = p.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
