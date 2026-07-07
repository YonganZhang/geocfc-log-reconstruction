"""经典 ML baseline:RandomForest + SVM(分类)/ SVR(重构)+ Linear。

SVM/SVR 在 1M 行上 O(n²) 不可行,默认对 train 做 well-aware 子采样 200K 行。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from .dataio import load_train, load_blind, load_leaderboard, load_penalty_matrix, N_CLASSES, TARGET_COL
from .features import prepare_xgb  # 复用 Bestagini
from .metric import all_metrics

REPORT_DIR = Path(__file__).resolve().parents[1] / "results"
REPORT_DIR.mkdir(exist_ok=True)

NUM_COLS = ["DEPTH_MD", "X_LOC", "Y_LOC", "Z_LOC",
             "CALI", "RSHA", "RMED", "RDEP", "RHOB", "GR",
             "NPHI", "PEF", "DTC", "SP", "BS", "ROP", "DCAL", "DRHO", "MUDWEIGHT", "RMIC"]


def _flatten_for_ml(train_df, *test_dfs):
    """复用 prepare_xgb 出 88 列 Bestagini 特征。"""
    X_tr, y_tr, rest, _ = prepare_xgb(train_df, *test_dfs, n_neig=1)
    outs = [(X_tr, y_tr)]
    for i in range(0, len(rest), 2):
        outs.append((rest[i], rest[i + 1]))
    return outs


# ============ 分类 ============

def run_classifier(model_name: str, n_subsample: int = 200_000, seed: int = 42):
    t0 = time.time()
    print(f"[*] ML-cls {model_name} subsample={n_subsample}")
    train_df = load_train(); blind_df = load_blind(); lb_df = load_leaderboard()
    A = load_penalty_matrix()

    parts = _flatten_for_ml(train_df, blind_df, lb_df)
    (X_tr, y_tr), (X_bl, y_bl), (X_lb, y_lb) = parts
    print(f"    X_tr={X_tr.shape} X_bl={X_bl.shape} X_lb={X_lb.shape}")

    rng = np.random.default_rng(seed)
    if n_subsample and len(X_tr) > n_subsample:
        idx = rng.choice(len(X_tr), size=n_subsample, replace=False)
        X_tr2, y_tr2 = X_tr[idx], y_tr[idx]
    else:
        X_tr2, y_tr2 = X_tr, y_tr

    if model_name == "rf":
        clf = RandomForestClassifier(n_estimators=200, max_depth=20, n_jobs=-1,
                                       class_weight="balanced_subsample", random_state=seed, verbose=0)
    elif model_name == "svm":
        # SVM 慢,要 scale + 子采样
        n_svm = min(50_000, len(X_tr2))
        idx2 = rng.choice(len(X_tr2), size=n_svm, replace=False)
        X_tr2, y_tr2 = X_tr2[idx2], y_tr2[idx2]
        scaler = StandardScaler().fit(X_tr2)
        X_tr2 = scaler.transform(X_tr2)
        X_bl = scaler.transform(X_bl); X_lb = scaler.transform(X_lb)
        clf = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                   decision_function_shape="ovr", random_state=seed)
        print(f"    SVM scaled + subsampled to {n_svm}")
    else:
        raise ValueError(model_name)

    print(f"    fitting on {len(X_tr2)} rows...")
    clf.fit(X_tr2, y_tr2)
    bl_pred = clf.predict(X_bl); lb_pred = clf.predict(X_lb)
    bm = all_metrics(y_bl, bl_pred, A)
    lm = all_metrics(y_lb, lb_pred, A)
    dur = time.time() - t0
    print(f"\n{model_name} — {dur/60:.1f}m")
    print(f"Blind: pen={bm['penalty']:.4f} acc={bm['accuracy']:.4f} f1={bm['f1_weighted']:.4f}")
    print(f"Open:  pen={lm['penalty']:.4f} acc={lm['accuracy']:.4f} f1={lm['f1_weighted']:.4f}")
    rpt = {"model": model_name, "task": "cls", "blind": bm, "leaderboard": lm,
            "duration_min": dur / 60, "n_subsample": n_subsample}
    p = REPORT_DIR / f"ml_{model_name}_cls_report.json"
    json.dump(rpt, open(p, "w"), indent=2)
    print(f"[saved] {p}")


# ============ 重构 ============

def _prepare_recon_tab(target: str = "DTC"):
    train_df = load_train(); blind_df = load_blind(); lb_df = load_leaderboard()
    df_all = pd.concat([train_df, blind_df, lb_df], ignore_index=True)
    sizes = [len(train_df), len(blind_df), len(lb_df)]
    feat_cols = [c for c in NUM_COLS if c != target]
    df_all_feat = df_all[feat_cols + ["WELL", "GROUP", "FORMATION", "DEPTH_MD"]].copy()
    for c in ("WELL", "GROUP", "FORMATION"):
        df_all_feat[c + "_code"] = df_all_feat[c].astype("category").cat.codes.astype(np.int32)
    df_all_feat = df_all_feat.drop(columns=["WELL", "GROUP", "FORMATION"])
    df_all_feat = df_all_feat.replace([np.inf, -np.inf], np.nan).fillna(-999).values.astype(np.float32)
    y_all = df_all[target].replace([np.inf, -np.inf], np.nan).values.astype(np.float32)
    valid_all = ~np.isnan(y_all)

    cursor = 0; out = []
    for n in sizes:
        sl = slice(cursor, cursor + n)
        X_seg = df_all_feat[sl]; y_seg = y_all[sl]; v_seg = valid_all[sl]
        out.append((X_seg[v_seg], y_seg[v_seg]))
        cursor += n
    return out  # [(X_tr,y_tr), (X_bl,y_bl), (X_lb,y_lb)]


def run_regressor(model_name: str, target: str = "DTC", n_subsample: int = 200_000, seed: int = 42):
    t0 = time.time()
    print(f"[*] ML-recon {model_name} target={target}")
    parts = _prepare_recon_tab(target=target)
    (X_tr, y_tr), (X_bl, y_bl), (X_lb, y_lb) = parts
    print(f"    X_tr={X_tr.shape} X_bl={X_bl.shape} X_lb={X_lb.shape}")

    rng = np.random.default_rng(seed)
    if n_subsample and len(X_tr) > n_subsample:
        idx = rng.choice(len(X_tr), size=n_subsample, replace=False)
        X_tr2, y_tr2 = X_tr[idx], y_tr[idx]
    else:
        X_tr2, y_tr2 = X_tr, y_tr

    if model_name == "rf":
        m = RandomForestRegressor(n_estimators=200, max_depth=20, n_jobs=-1, random_state=seed, verbose=0)
    elif model_name == "linear":
        scaler = StandardScaler().fit(X_tr2)
        X_tr2 = scaler.transform(X_tr2); X_bl = scaler.transform(X_bl); X_lb = scaler.transform(X_lb)
        m = LinearRegression(n_jobs=-1)
    elif model_name == "svr":
        n_svm = min(30_000, len(X_tr2))
        idx2 = rng.choice(len(X_tr2), size=n_svm, replace=False)
        X_tr2, y_tr2 = X_tr2[idx2], y_tr2[idx2]
        scaler = StandardScaler().fit(X_tr2)
        X_tr2 = scaler.transform(X_tr2); X_bl = scaler.transform(X_bl); X_lb = scaler.transform(X_lb)
        m = SVR(kernel="rbf", C=1.0, gamma="scale", cache_size=1024)
        print(f"    SVR scaled + subsampled to {n_svm}")
    else:
        raise ValueError(model_name)

    print(f"    fitting on {len(X_tr2)} rows...")
    m.fit(X_tr2, y_tr2)
    def metrics(y_true, y_pred):
        err = y_pred - y_true
        return {"rmse": float(np.sqrt(np.mean(err ** 2))),
                 "mae": float(np.mean(np.abs(err))),
                 "r2": float(1 - np.mean(err ** 2) / max(1e-9, float(np.var(y_true))))}
    bm = metrics(y_bl, m.predict(X_bl))
    lm = metrics(y_lb, m.predict(X_lb))
    dur = time.time() - t0
    print(f"\n{model_name} — {dur/60:.1f}m")
    print(f"Blind: R2={bm['r2']:.4f} MAE={bm['mae']:.2f} RMSE={bm['rmse']:.2f}")
    print(f"Open:  R2={lm['r2']:.4f} MAE={lm['mae']:.2f} RMSE={lm['rmse']:.2f}")
    rpt = {"model": model_name, "task": "recon", "target": target,
            "blind": bm, "leaderboard": lm, "duration_min": dur / 60}
    p = REPORT_DIR / f"ml_{model_name}_recon_{target}_report.json"
    json.dump(rpt, open(p, "w"), indent=2)
    print(f"[saved] {p}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["cls", "recon"], required=True)
    p.add_argument("--model", required=True, help="rf|svm(cls) / rf|svr|linear(recon)")
    p.add_argument("--target", default="DTC")
    p.add_argument("--subsample", type=int, default=200_000)
    a = p.parse_args()
    if a.task == "cls":
        run_classifier(a.model, n_subsample=a.subsample)
    else:
        run_regressor(a.model, target=a.target, n_subsample=a.subsample)


if __name__ == "__main__":
    main()
