"""DL 分类训练 v3 — 加 focal loss + EMA + cosine warmup + 5-fold well-aware split。"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataio import load_train, load_blind, load_leaderboard, load_penalty_matrix, N_CLASSES
from .dl_data import prepare_dl, WellWindowDataset, NUM_COLS
from .metric import all_metrics
from .models_dl import build, MODEL_NAMES


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.1):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)
        self.ls = label_smoothing

    def forward(self, logits, target):
        n_cls = logits.size(-1)
        log_p = F.log_softmax(logits, dim=-1)
        # label smoothing CE
        if self.ls > 0:
            onehot = F.one_hot(target, n_cls).float()
            smooth = onehot * (1 - self.ls) + self.ls / n_cls
            ce = -(smooth * log_p)
            if self.weight is not None:
                ce = ce * self.weight.view(1, -1)
            ce_per_sample = ce.sum(dim=-1)
        else:
            ce_per_sample = F.nll_loss(log_p, target, weight=self.weight, reduction="none")
        pt = log_p.gather(1, target.unsqueeze(1)).squeeze(1).exp()
        focal = (1 - pt) ** self.gamma
        return (focal * ce_per_sample).mean()


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
    def apply(self, model):
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}
        sd = model.state_dict()
        for k, v in self.shadow.items(): sd[k] = v
        model.load_state_dict(sd)
    def restore(self, model):
        sd = model.state_dict()
        for k, v in self._backup.items(): sd[k] = v
        model.load_state_dict(sd)


def cosine_warmup_sched(opt, total_steps, warmup_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def well_aware_fold(n_wells, n_folds, fold_id, seed=42):
    rng = np.random.default_rng(seed)
    idx = np.arange(n_wells); rng.shuffle(idx)
    chunks = np.array_split(idx, n_folds)
    val_idx = set(chunks[fold_id].tolist())
    tr_idx = [i for i in idx if i not in val_idx]
    return tr_idx, sorted(val_idx)

REPORT_DIR = Path(__file__).resolve().parents[1] / "results"
REPORT_DIR.mkdir(exist_ok=True)


def _compute_class_weight(wells, n_classes: int) -> torch.Tensor:
    cnt = np.zeros(n_classes, dtype=np.float64)
    for _, _, _, _, y, _ in wells:
        for c in range(n_classes):
            cnt[c] += (y == c).sum()
    cnt = np.maximum(cnt, 1.0)
    w = 1.0 / cnt
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def _collate(batch):
    xs, cs, ms, ts, ys = zip(*batch)
    return (torch.stack(xs), torch.stack(cs), torch.stack(ms), torch.stack(ts),
             torch.tensor(ys, dtype=torch.long))


def evaluate(model, wells, seq_len, A, device, batch_size=2048):
    ds = WellWindowDataset(wells, seq_len)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=_collate)
    model.eval()
    preds, ys = [], []
    with torch.no_grad():
        for x, c, m, t, y in dl:
            x = x.to(device, non_blocking=True); c = c.to(device); m = m.to(device); t = t.to(device)
            logit = model(x, c, m, timespans=t)
            preds.append(logit.argmax(dim=-1).cpu().numpy())
            ys.append(y.numpy())
    return all_metrics(np.concatenate(ys), np.concatenate(preds), A)


def run(model_name: str, seq_len: int = 64, epochs: int = 10, lr: float = 1e-3,
         batch_size: int = 512, val_well_frac: float = 0.1, seed: int = 42,
         device: str = "cuda", quick: bool = False, augment: bool = False,
         use_class_weight: bool = True, tag: str = "",
         fold_id: int = -1, n_folds: int = 5,
         use_focal: bool = False, focal_gamma: float = 2.0, label_smoothing: float = 0.0,
         use_ema: bool = False, ema_decay: float = 0.999,
         use_warmup: bool = False, warmup_frac: float = 0.05,
         save_preds: bool = False):
    torch.manual_seed(seed); np.random.seed(seed)
    t0 = time.time()
    print(f"[*] {model_name} seq={seq_len} ep={epochs} lr={lr} bs={batch_size} aug={augment} cw={use_class_weight}")

    train_df = load_train(); blind_df = load_blind(); lb_df = load_leaderboard()
    A = load_penalty_matrix()
    if quick:
        wells = train_df["WELL"].unique()[:20]
        train_df = train_df[train_df["WELL"].isin(wells)].reset_index(drop=True)
        epochs = 2

    arrays, cat_sizes = prepare_dl(train_df, blind_df, lb_df, augment=augment)
    train_wells, blind_wells, lb_wells = arrays
    num_dim = train_wells[0][0].shape[1]
    print(f"    num_dim={num_dim} cat_sizes={cat_sizes} train_wells={len(train_wells)}")

    if fold_id >= 0:
        tr_idx, va_idx = well_aware_fold(len(train_wells), n_folds, fold_id, seed=seed)
        tr_wells = [train_wells[i] for i in tr_idx]
        val_wells = [train_wells[i] for i in va_idx]
        print(f"    FOLD {fold_id}/{n_folds}: train={len(tr_wells)} val={len(val_wells)}")
    else:
        rng = np.random.default_rng(seed)
        idx = np.arange(len(train_wells)); rng.shuffle(idx)
        n_val = max(1, int(len(idx) * val_well_frac))
        val_wells = [train_wells[i] for i in idx[:n_val]]
        tr_wells = [train_wells[i] for i in idx[n_val:]]

    ds = WellWindowDataset(tr_wells, seq_len)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, collate_fn=_collate)

    model = build(model_name, num_dim, cat_sizes, head="cls", n_classes=N_CLASSES).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    params={n_params:,}")

    cw = _compute_class_weight(tr_wells, N_CLASSES).to(device) if use_class_weight else None
    if use_focal:
        loss_fn = FocalLoss(gamma=focal_gamma, weight=cw, label_smoothing=label_smoothing).to(device)
    else:
        loss_fn = nn.CrossEntropyLoss(weight=cw, label_smoothing=label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = epochs * max(1, len(dl))
    if use_warmup:
        sched = cosine_warmup_sched(opt, total_steps, int(warmup_frac * total_steps))
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    ema = EMA(model, decay=ema_decay) if use_ema else None

    best_val = -1e9; best_state = None
    for ep in range(1, epochs + 1):
        model.train(); s = 0.0; n = 0
        for x, c, m, t, y in dl:
            x = x.to(device, non_blocking=True); c = c.to(device); m = m.to(device); t = t.to(device); y = y.to(device)
            logit = model(x, c, m, timespans=t); loss = loss_fn(logit, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if ema is not None: ema.update(model)
            s += loss.item(); n += 1
        # 用 EMA 权重做 val
        if ema is not None:
            ema.apply(model)
        v = evaluate(model, val_wells, seq_len, A, device)
        if ema is not None:
            ema.restore(model)
        print(f"    ep {ep}/{epochs} loss={s/n:.3f} val pen={v['penalty']:.4f} acc={v['accuracy']:.4f}")
        if v["penalty"] > best_val:
            best_val = v["penalty"]
            if ema is not None:
                ema.apply(model)
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
                ema.restore(model)
            else:
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}

    if best_state: model.load_state_dict(best_state)
    bm = evaluate(model, blind_wells, seq_len, A, device)
    lm = evaluate(model, lb_wells, seq_len, A, device)

    # 保存 blind/lb 预测概率(用于 ensemble)
    if save_preds:
        from torch.utils.data import DataLoader as _DL
        def _pred_proba(wells):
            ds = WellWindowDataset(wells, seq_len)
            dl_ = _DL(ds, batch_size=2048, shuffle=False, num_workers=0, collate_fn=_collate)
            model.eval(); ps = []
            with torch.no_grad():
                for x, c, m, t, y in dl_:
                    x=x.to(device); c=c.to(device); m=m.to(device); t=t.to(device)
                    ps.append(torch.softmax(model(x,c,m,timespans=t), dim=-1).cpu().numpy())
            return np.concatenate(ps)
        proba_b = _pred_proba(blind_wells); proba_l = _pred_proba(lb_wells)
        sfx = f"_{tag}" if tag else ""
        np.save(REPORT_DIR / f"preds_cls_{model_name}{sfx}_fold{fold_id}_blind.npy", proba_b)
        np.save(REPORT_DIR / f"preds_cls_{model_name}{sfx}_fold{fold_id}_lb.npy", proba_l)
        print(f"    saved fold {fold_id} preds")
    dur = time.time() - t0
    print(f"\n{'='*60}\n{model_name}{(' '+tag) if tag else ''} — {dur/60:.1f}m, params={n_params:,}")
    print(f"Blind: pen={bm['penalty']:.4f} acc={bm['accuracy']:.4f} f1={bm['f1_weighted']:.4f}")
    print(f"Open:  pen={lm['penalty']:.4f} acc={lm['accuracy']:.4f} f1={lm['f1_weighted']:.4f}")

    rpt = {"model": model_name, "n_params": n_params,
           "config": {"seq_len": seq_len, "epochs": epochs, "lr": lr, "bs": batch_size,
                       "val_well_frac": val_well_frac, "seed": seed, "augment": augment,
                       "class_weight": use_class_weight, "tag": tag},
           "val_best_penalty": best_val, "blind": bm, "leaderboard": lm,
           "duration_min": dur / 60}
    suffix = f"_{tag}" if tag else ""
    p = REPORT_DIR / f"dl_{model_name}{suffix}_report.json"
    json.dump(rpt, open(p, "w"), indent=2)
    print(f"[saved] {p}")
    return rpt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODEL_NAMES, required=True)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--no-class-weight", action="store_true")
    p.add_argument("--tag", default="v2")
    p.add_argument("--fold-id", type=int, default=-1)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--use-focal", action="store_true")
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--use-ema", action="store_true")
    p.add_argument("--use-warmup", action="store_true")
    p.add_argument("--save-preds", action="store_true")
    a = p.parse_args()
    run(a.model, seq_len=a.seq_len, epochs=a.epochs, lr=a.lr, batch_size=a.batch_size,
        seed=a.seed, quick=a.quick, augment=a.augment,
        use_class_weight=not a.no_class_weight, tag=a.tag,
        fold_id=a.fold_id, n_folds=a.n_folds,
        use_focal=a.use_focal, focal_gamma=a.focal_gamma, label_smoothing=a.label_smoothing,
        use_ema=a.use_ema, use_warmup=a.use_warmup, save_preds=a.save_preds)


if __name__ == "__main__":
    main()
