"""P11.5 跨 GROUP(地层组)R² 分析:用已保存的预测,按 GROUP 切分 blind R²。

输入:results/preds_recon_DTC_{model}_{tag}_fold*.npz
输出:每模型 × 每 GROUP 的 R² 表。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .dataio import DATA_DIR, TARGET_COL

REPORT_DIR = Path(__file__).resolve().parents[1] / "results"


def load_blind_meta(target="DTC"):
    df = pd.read_csv(DATA_DIR / "hidden_test.csv", sep=";")
    df = df.sort_values(["WELL", "DEPTH_MD"]).reset_index(drop=True)
    df["GROUP_s"] = df["GROUP"].astype("string").fillna("UNK")
    df["target_valid"] = (~df[target].isna()).values
    return df


def compute_r2(y_true, y_pred):
    mse = np.mean((y_pred - y_true) ** 2)
    var = np.var(y_true)
    return 1 - mse / max(1e-9, var)


def analyze(model: str, target: str = "DTC", tag: str = "pro", n_folds: int = 3):
    blind_meta = load_blind_meta(target)
    # 只保留 target 非缺失的行(跟训练 only_valid_center=True 对齐)
    valid = blind_meta[blind_meta["target_valid"]].reset_index(drop=True)

    pred_sum = None; mu = sd = None
    K = 0
    for f in range(n_folds):
        p = REPORT_DIR / f"preds_recon_{target}_{model}_{tag}_fold{f}.npz"
        if not p.exists(): print(f"  skip fold {f}"); continue
        d = np.load(p)
        if pred_sum is None:
            pred_sum = np.zeros_like(d["blind_pred_norm"], dtype=np.float64)
            mu = float(d["tgt_mean"]); sd = float(d["tgt_std"])
        pred_sum += d["blind_pred_norm"]; K += 1
    if K == 0: print("no folds"); return
    pred_norm = pred_sum / K
    y_norm = np.load(REPORT_DIR / f"preds_recon_{target}_{model}_{tag}_fold0.npz")["blind_y_norm"]
    pred = pred_norm * sd + mu
    y = y_norm * sd + mu

    if len(pred) != len(valid):
        print(f"WARN length mismatch: pred {len(pred)} vs valid_meta {len(valid)},截到 min")
        m = min(len(pred), len(valid))
        pred = pred[:m]; y = y[:m]; valid = valid.iloc[:m].reset_index(drop=True)

    rows = []
    overall_r2 = compute_r2(y, pred)
    rows.append({"GROUP": "ALL", "n": len(y), "R2": round(overall_r2, 4),
                 "MAE": round(float(np.mean(np.abs(pred - y))), 2)})
    group_arr = valid["GROUP_s"].astype(str).values
    for g in sorted(set(group_arr)):
        mask_g = np.array(group_arr == g)
        n_g = int(mask_g.sum())
        if n_g < 100: continue
        r2 = compute_r2(y[mask_g], pred[mask_g])
        rows.append({"GROUP": g, "n": n_g, "R2": round(r2, 4),
                     "MAE": round(float(np.mean(np.abs(pred[mask_g] - y[mask_g]))), 2)})
    df = pd.DataFrame(rows).sort_values("n", ascending=False)
    out = REPORT_DIR / f"group_r2_{model}_{tag}.csv"
    df.to_csv(out, index=False)
    print(f"\n=== {model} ({tag}) — Per-GROUP R² (3-fold ensemble) ===")
    print(df.to_string(index=False))
    print(f"[saved] {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", default="DTC")
    p.add_argument("--models", nargs="+", default=["lnn_v3a", "informer", "autoformer"])
    p.add_argument("--tags", nargs="+", default=["pro", "pro_fair", "pro_fair"])
    p.add_argument("--n-folds", type=int, default=3)
    a = p.parse_args()
    for m, t in zip(a.models, a.tags):
        analyze(m, target=a.target, tag=t, n_folds=a.n_folds)


if __name__ == "__main__":
    main()
