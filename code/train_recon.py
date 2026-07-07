"""测井曲线重构 — mask 某条曲线(默认 DTC)作为目标,用其它曲线 + 静态地质特征预测。

任务定义:
- target = DTC(声波,缺失率高的关键曲线)
- input = 其它 19 列数值测井 + GROUP/FORMATION/WELL embedding + 缺失 mask
- 只在 target 原本「非缺失」位置训练 + 评测
- 指标:R²、MAE、RMSE
- split:well-aware,从 train 拿 80 井训练 / 8 井 val,blind 10 井评(blind 也包含 DTC 测量)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .dataio import load_train, load_blind, load_leaderboard
from .dl_data import NUM_COLS, CAT_COLS, _build_cat_vocab, _encode_cats
from .models_dl import build, MODEL_NAMES

REPORT_DIR = Path(__file__).resolve().parents[1] / "results"
REPORT_DIR.mkdir(exist_ok=True)


def _prepare_recon(train_df: pd.DataFrame, blind_df: pd.DataFrame, lb_df: pd.DataFrame,
                    target: str = "DTC"):
    assert target in NUM_COLS, target
    df_all = pd.concat([train_df, blind_df, lb_df], ignore_index=True)
    vocabs = _build_cat_vocab(df_all)

    sizes = [len(train_df), len(blind_df), len(lb_df)]
    feat_cols = [c for c in NUM_COLS if c != target]
    train_seg = df_all.iloc[: sizes[0]]
    raw_train = train_seg[feat_cols].replace([np.inf, -np.inf], np.nan)
    feat_mean = raw_train.mean(skipna=True).values.astype(np.float32)
    feat_std = raw_train.std(skipna=True).values.astype(np.float32)
    tgt_train = train_seg[target].replace([np.inf, -np.inf], np.nan)
    tgt_mean = float(tgt_train.mean(skipna=True))
    tgt_std = float(tgt_train.std(skipna=True))

    def _segment(df, n0, n1):
        seg = df_all.iloc[n0:n1]
        out = []
        for well, g in seg.groupby("WELL", sort=False):
            g = g.sort_values("DEPTH_MD").reset_index(drop=True)
            raw_feat = g[feat_cols].replace([np.inf, -np.inf], np.nan)
            mask = (~raw_feat.isna()).values.astype(np.float32)
            X_num = raw_feat.fillna(0.0).values.astype(np.float32)
            X_num = ((X_num - feat_mean) / (feat_std + 1e-6)) * mask
            X_cat = _encode_cats(g, vocabs)
            depth = g["DEPTH_MD"].values.astype(np.float32)
            ts = np.clip(np.concatenate([[1.0], np.diff(depth)]).astype(np.float32), 1e-3, 10.0)
            y_raw = g[target].replace([np.inf, -np.inf], np.nan).values.astype(np.float32)
            y_valid = ~np.isnan(y_raw)
            y_norm = (np.nan_to_num(y_raw, nan=0.0) - tgt_mean) / (tgt_std + 1e-6)
            out.append((X_num, X_cat, mask, ts, y_norm.astype(np.float32),
                         y_valid.astype(np.float32), well))
        return out

    cursor = 0; outs = []
    for n in sizes:
        outs.append(_segment(df_all, cursor, cursor + n)); cursor += n
    cat_sizes = [len(vocabs[c]) + 1 for c in CAT_COLS]
    return outs, cat_sizes, len(feat_cols), (tgt_mean, tgt_std)


class ReconDataset(Dataset):
    def __init__(self, wells, seq_len=64, only_valid_center=True):
        self.seq_len = seq_len; self.half = seq_len // 2
        self._X, self._C, self._M, self._T = [], [], [], []
        self._Y, self._V = [], []
        self.idx = []
        for X_num, X_cat, mask, ts, y_norm, y_valid, wn in wells:
            n = len(X_num); half = self.half
            self._X.append(np.vstack([np.zeros((half, X_num.shape[1]), dtype=np.float32), X_num,
                                       np.zeros((half, X_num.shape[1]), dtype=np.float32)]))
            self._C.append(np.vstack([np.zeros((half, X_cat.shape[1]), dtype=np.int64), X_cat,
                                       np.zeros((half, X_cat.shape[1]), dtype=np.int64)]))
            self._M.append(np.vstack([np.zeros((half, mask.shape[1]), dtype=np.float32), mask,
                                       np.zeros((half, mask.shape[1]), dtype=np.float32)]))
            self._T.append(np.concatenate([np.ones(half, dtype=np.float32), ts.astype(np.float32),
                                            np.ones(half, dtype=np.float32)]))
            self._Y.append(y_norm); self._V.append(y_valid)
            aid = len(self._X) - 1
            for c in range(n):
                if not only_valid_center or y_valid[c] > 0.5:
                    self.idx.append((aid, c))

    def __len__(self): return len(self.idx)

    def __getitem__(self, i):
        aid, c = self.idx[i]
        s = slice(c, c + 2 * self.half)
        return (torch.from_numpy(self._X[aid][s]),
                torch.from_numpy(self._C[aid][s]),
                torch.from_numpy(self._M[aid][s]),
                torch.from_numpy(self._T[aid][s]),
                float(self._Y[aid][c]),
                float(self._V[aid][c]))


def _collate(batch):
    xs, cs, ms, ts, ys, vs = zip(*batch)
    return (torch.stack(xs), torch.stack(cs), torch.stack(ms), torch.stack(ts),
             torch.tensor(ys, dtype=torch.float32),
             torch.tensor(vs, dtype=torch.float32))


def _metrics_unnorm(y_pred_norm, y_true_norm, mu, sd):
    y_pred = y_pred_norm * sd + mu
    y_true = y_true_norm * sd + mu
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - mse / max(1e-9, float(np.var(y_true)))),
    }


def evaluate(model, wells, seq_len, device, tgt_stats, only_valid=True, batch_size=2048):
    ds = ReconDataset(wells, seq_len, only_valid_center=only_valid)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=_collate)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, c, m, t, y, v in dl:
            x = x.to(device); c = c.to(device); m = m.to(device); t = t.to(device)
            p = model(x, c, m, timespans=t).squeeze(-1)
            preds.append(p.cpu().numpy()); trues.append(y.numpy())
    return _metrics_unnorm(np.concatenate(preds), np.concatenate(trues), *tgt_stats)


def well_aware_fold(n_wells, n_folds, fold_id, seed=42):
    rng = np.random.default_rng(seed)
    idx = np.arange(n_wells); rng.shuffle(idx)
    chunks = np.array_split(idx, n_folds)
    val_idx = set(chunks[fold_id].tolist())
    tr_idx = [i for i in idx if i not in val_idx]
    return tr_idx, sorted(val_idx)


def run(model_name: str, target: str = "DTC", seq_len: int = 64, epochs: int = 12,
         lr: float = 1e-3, batch_size: int = 512, val_well_frac: float = 0.1,
         seed: int = 42, device: str = "cuda", quick: bool = False, tag: str = "v1",
         fold_id: int = -1, n_folds: int = 5,
         use_warmup: bool = False, warmup_frac: float = 0.05,
         use_ema: bool = False, ema_decay: float = 0.999,
         use_quantile: bool = False, q_low: float = 0.1, q_high: float = 0.9,
         save_preds: bool = False):
    torch.manual_seed(seed); np.random.seed(seed)
    t0 = time.time()
    print(f"[*] RECON {model_name} target={target} seq={seq_len} ep={epochs}")

    train_df = load_train(); blind_df = load_blind(); lb_df = load_leaderboard()
    if quick:
        wells = train_df["WELL"].unique()[:20]
        train_df = train_df[train_df["WELL"].isin(wells)].reset_index(drop=True)
        epochs = 2

    outs, cat_sizes, num_dim, tgt_stats = _prepare_recon(train_df, blind_df, lb_df, target=target)
    tr_all, bl_wells, lb_wells = outs
    print(f"    num_dim={num_dim} cat={cat_sizes} train_wells={len(tr_all)} target={target} mu={tgt_stats[0]:.2f} sd={tgt_stats[1]:.2f}")

    if fold_id >= 0:
        tr_idx, va_idx = well_aware_fold(len(tr_all), n_folds, fold_id, seed=seed)
        tr_wells = [tr_all[i] for i in tr_idx]
        val_wells = [tr_all[i] for i in va_idx]
        print(f"    FOLD {fold_id}/{n_folds}: train={len(tr_wells)} val={len(val_wells)}")
    else:
        rng = np.random.default_rng(seed)
        idx = np.arange(len(tr_all)); rng.shuffle(idx)
        n_val = max(1, int(len(idx) * val_well_frac))
        val_wells = [tr_all[i] for i in idx[:n_val]]
        tr_wells = [tr_all[i] for i in idx[n_val:]]
    print(f"    train_wells={len(tr_wells)} val_wells={len(val_wells)} blind={len(bl_wells)} lb={len(lb_wells)}")

    ds = ReconDataset(tr_wells, seq_len, only_valid_center=True)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, collate_fn=_collate)
    print(f"    train_samples={len(ds)}")

    model = build(model_name, num_dim, cat_sizes, head="reg").to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    params={n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = epochs * max(1, len(dl))
    if use_warmup:
        from .train_dl import cosine_warmup_sched, EMA
        sched = cosine_warmup_sched(opt, total_steps, int(warmup_frac * total_steps))
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    ema = None
    if use_ema:
        from .train_dl import EMA
        ema = EMA(model, decay=ema_decay)
    loss_huber = nn.SmoothL1Loss(reduction="none")
    def loss_fn(pred, target):
        l = loss_huber(pred, target)
        if use_quantile:
            err = target - pred
            ql = torch.maximum(q_low * err, (q_low - 1) * err)
            qh = torch.maximum(q_high * err, (q_high - 1) * err)
            l = l + 0.3 * (ql + qh)
        return l

    best_r2 = -1e9; best_state = None
    for ep in range(1, epochs + 1):
        model.train(); s = 0.0; n = 0
        for x, c, m, t, y, v in dl:
            x = x.to(device); c = c.to(device); m = m.to(device); t = t.to(device); y = y.to(device); v = v.to(device)
            p = model(x, c, m, timespans=t).squeeze(-1)
            loss = (loss_fn(p, y) * v).sum() / v.sum().clamp(min=1)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if ema is not None: ema.update(model)
            s += loss.item(); n += 1
        if ema is not None: ema.apply(model)
        v_m = evaluate(model, val_wells, seq_len, device, tgt_stats)
        if ema is not None: ema.restore(model)
        print(f"    ep {ep}/{epochs} loss={s/n:.4f} val R2={v_m['r2']:.4f} MAE={v_m['mae']:.2f} RMSE={v_m['rmse']:.2f}")
        if v_m["r2"] > best_r2:
            best_r2 = v_m["r2"]
            if ema is not None:
                ema.apply(model)
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
                ema.restore(model)
            else:
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}

    if best_state: model.load_state_dict(best_state)
    bm = evaluate(model, bl_wells, seq_len, device, tgt_stats)
    lm = evaluate(model, lb_wells, seq_len, device, tgt_stats)

    if save_preds:
        from torch.utils.data import DataLoader as _DL
        def _pred(wells):
            ds = ReconDataset(wells, seq_len, only_valid_center=True)
            dl_ = _DL(ds, batch_size=2048, shuffle=False, num_workers=0, collate_fn=_collate)
            model.eval(); ps = []; ys = []
            with torch.no_grad():
                for x, c, m, ti, y, vv in dl_:
                    x=x.to(device); c=c.to(device); m=m.to(device); ti=ti.to(device)
                    p_=model(x,c,m,timespans=ti).squeeze(-1).cpu().numpy()
                    ps.append(p_); ys.append(y.numpy())
            return np.concatenate(ps), np.concatenate(ys)
        pb, yb = _pred(bl_wells); pl, yl = _pred(lb_wells)
        sfx = f"_{tag}" if tag else ""
        mu, sd = tgt_stats
        np.savez(REPORT_DIR / f"preds_recon_{target}_{model_name}{sfx}_fold{fold_id}.npz",
                  blind_pred_norm=pb, blind_y_norm=yb, lb_pred_norm=pl, lb_y_norm=yl,
                  tgt_mean=mu, tgt_std=sd)
        print(f"    saved fold {fold_id} preds")
    dur = time.time() - t0
    print(f"\n{'='*60}\nRECON {model_name}/{target} — {dur/60:.1f}m, params={n_params:,}")
    print(f"Blind: R2={bm['r2']:.4f} MAE={bm['mae']:.2f} RMSE={bm['rmse']:.2f}")
    print(f"Open:  R2={lm['r2']:.4f} MAE={lm['mae']:.2f} RMSE={lm['rmse']:.2f}")

    rpt = {"model": model_name, "task": "recon", "target": target, "n_params": n_params,
           "tgt_mean": tgt_stats[0], "tgt_std": tgt_stats[1],
           "config": {"seq_len": seq_len, "epochs": epochs, "lr": lr, "bs": batch_size,
                       "val_well_frac": val_well_frac, "seed": seed, "tag": tag},
           "val_best_r2": best_r2, "blind": bm, "leaderboard": lm,
           "duration_min": dur / 60}
    p = REPORT_DIR / f"recon_{target}_{model_name}_{tag}_report.json"
    json.dump(rpt, open(p, "w"), indent=2)
    print(f"[saved] {p}")
    return rpt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODEL_NAMES, required=True)
    p.add_argument("--target", default="DTC")
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--tag", default="v1")
    p.add_argument("--fold-id", type=int, default=-1)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--use-warmup", action="store_true")
    p.add_argument("--use-ema", action="store_true")
    p.add_argument("--use-quantile", action="store_true")
    p.add_argument("--save-preds", action="store_true")
    a = p.parse_args()
    run(a.model, target=a.target, seq_len=a.seq_len, epochs=a.epochs, lr=a.lr,
        batch_size=a.batch_size, seed=a.seed, quick=a.quick, tag=a.tag,
        fold_id=a.fold_id, n_folds=a.n_folds,
        use_warmup=a.use_warmup, use_ema=a.use_ema, use_quantile=a.use_quantile,
        save_preds=a.save_preds)


if __name__ == "__main__":
    main()
