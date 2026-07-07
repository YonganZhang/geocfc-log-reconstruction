"""5-fold ensemble 聚合 — 平均 proba (分类) 或 平均预测 (重构)。"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

from .dataio import load_blind, load_leaderboard, load_penalty_matrix, map_labels, TARGET_COL, N_CLASSES
from .metric import all_metrics

ROOT = Path(__file__).resolve().parents[1] / "results"


def ensemble_cls(model_name: str, tag: str = "pro", n_folds: int = 5):
    A = load_penalty_matrix()
    blind = load_blind(); lb = load_leaderboard()
    y_b = map_labels(blind[TARGET_COL].values).astype(int)
    y_l = map_labels(lb[TARGET_COL].values).astype(int)

    proba_b_sum = np.zeros((len(y_b), N_CLASSES))
    proba_l_sum = np.zeros((len(y_l), N_CLASSES))
    found = []
    for f in range(n_folds):
        bp = ROOT / f"preds_cls_{model_name}_{tag}_fold{f}_blind.npy"
        lp = ROOT / f"preds_cls_{model_name}_{tag}_fold{f}_lb.npy"
        if not (bp.exists() and lp.exists()):
            print(f"  fold {f} missing, skip"); continue
        proba_b_sum += np.load(bp); proba_l_sum += np.load(lp)
        found.append(f)
    K = len(found)
    if K == 0:
        print("no folds"); return
    proba_b = proba_b_sum / K; proba_l = proba_l_sum / K
    pred_b = proba_b.argmax(1); pred_l = proba_l.argmax(1)
    bm = all_metrics(y_b, pred_b, A); lm = all_metrics(y_l, pred_l, A)
    print(f"=== {model_name} {tag} ENSEMBLE ({K} folds) ===")
    print(f"Blind: pen={bm['penalty']:.4f} acc={bm['accuracy']:.4f} f1={bm['f1_weighted']:.4f}")
    print(f"Open:  pen={lm['penalty']:.4f} acc={lm['accuracy']:.4f} f1={lm['f1_weighted']:.4f}")
    rpt = {"model": f"{model_name}_{tag}_ensemble", "n_folds": K, "fold_ids": found,
            "blind": bm, "leaderboard": lm, "task": "cls"}
    p = ROOT / f"ensemble_cls_{model_name}_{tag}_report.json"
    json.dump(rpt, open(p, "w"), indent=2)
    print(f"[saved] {p}")


def ensemble_recon(model_name: str, target: str = "DTC", tag: str = "pro", n_folds: int = 5):
    pb_sum = pl_sum = None; yb = yl = None; mu = sd = None; K = 0
    for f in range(n_folds):
        path = ROOT / f"preds_recon_{target}_{model_name}_{tag}_fold{f}.npz"
        if not path.exists():
            print(f"  fold {f} missing"); continue
        d = np.load(path)
        if pb_sum is None:
            pb_sum = np.zeros_like(d["blind_pred_norm"], dtype=np.float64)
            pl_sum = np.zeros_like(d["lb_pred_norm"], dtype=np.float64)
            yb = d["blind_y_norm"]; yl = d["lb_y_norm"]
            mu = float(d["tgt_mean"]); sd = float(d["tgt_std"])
        pb_sum += d["blind_pred_norm"]; pl_sum += d["lb_pred_norm"]; K += 1
    if K == 0:
        print("no folds"); return
    pb = pb_sum / K; pl = pl_sum / K
    def metrics(p_norm, y_norm):
        p_real = p_norm * sd + mu; y_real = y_norm * sd + mu
        err = p_real - y_real
        mse = float(np.mean(err ** 2))
        return {"rmse": float(np.sqrt(mse)),
                 "mae": float(np.mean(np.abs(err))),
                 "r2": float(1 - mse / max(1e-9, float(np.var(y_real))))}
    bm = metrics(pb, yb); lm = metrics(pl, yl)
    print(f"=== {model_name} {tag} RECON ENSEMBLE ({K} folds) ===")
    print(f"Blind: R2={bm['r2']:.4f} MAE={bm['mae']:.2f} RMSE={bm['rmse']:.2f}")
    print(f"Open:  R2={lm['r2']:.4f} MAE={lm['mae']:.2f} RMSE={lm['rmse']:.2f}")
    rpt = {"model": f"{model_name}_{tag}_ensemble", "target": target, "n_folds": K,
            "blind": bm, "leaderboard": lm, "task": "recon"}
    p = ROOT / f"ensemble_recon_{target}_{model_name}_{tag}_report.json"
    json.dump(rpt, open(p, "w"), indent=2)
    print(f"[saved] {p}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["cls", "recon"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--target", default="DTC")
    p.add_argument("--tag", default="pro")
    p.add_argument("--n-folds", type=int, default=5)
    a = p.parse_args()
    if a.task == "cls":
        ensemble_cls(a.model, tag=a.tag, n_folds=a.n_folds)
    else:
        ensemble_recon(a.model, target=a.target, tag=a.tag, n_folds=a.n_folds)


if __name__ == "__main__":
    main()
