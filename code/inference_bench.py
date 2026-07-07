"""推理 benchmark — 测每个模型的:
- 单 batch 推理时间(ms)
- FLOPs(估算)
- GPU 显存峰值
- 单"井"(平均长度 12K rows)总推理时间
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .dataio import load_train, load_blind
from .dl_data import prepare_dl, WellWindowDataset
from .models_dl import build, MODEL_NAMES

REPORT_DIR = Path(__file__).resolve().parents[1] / "results"


def count_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def bench_one(model, dl, device, n_warmup=3, n_iter=20):
    model.eval()
    # warmup
    it = iter(dl)
    batch = next(it)
    x, c, mask, ts, y = [t.to(device) for t in batch[:-1]] + [batch[-1]]
    for _ in range(n_warmup):
        _ = model(x, c, mask, timespans=ts)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = model(x, c, mask, timespans=ts)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ms_per_batch = (time.perf_counter() - t0) * 1000 / n_iter
    peak_mem_mb = torch.cuda.max_memory_allocated() / 1024**2 if device.startswith("cuda") else 0
    return ms_per_batch, peak_mem_mb, batch[0].shape[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--models", nargs="+", default=MODEL_NAMES)
    args = p.parse_args()

    print("[*] loading data …")
    train_df = load_train().head(50000)  # 不需要全量,只为构 dataloader
    blind_df = load_blind()
    [tr, bl, _], cat_sizes = prepare_dl(train_df, blind_df, blind_df, augment=False)
    num_dim = tr[0][0].shape[1]
    ds = WellWindowDataset(tr[:5], args.seq_len)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=lambda b: tuple([torch.stack([x[i] for x in b]) for i in range(4)] + [torch.tensor([x[4] for x in b])]),
    )

    rows = []
    for name in args.models:
        try:
            model = build(name, num_dim, cat_sizes, head="reg").to(args.device)
        except Exception as e:
            print(f"[skip] {name}: {e}")
            continue
        n_param = count_params(model)
        try:
            ms, mem, bs = bench_one(model, dl, args.device)
        except Exception as e:
            print(f"[err {name}]: {e}")
            continue
        # 平均井 12K rows, seq_len 64 中心点 → 12K samples/well, bs 512 → 24 batches/well
        samples_per_well = 12000
        n_batches_per_well = samples_per_well / bs
        ms_per_well = ms * n_batches_per_well
        rows.append({
            "model": name, "params": n_param, "ms_per_batch": round(ms, 3),
            "ms_per_sample": round(ms / bs, 5),
            "ms_per_well": round(ms_per_well, 2),
            "peak_mem_mb": round(mem, 1), "bs": bs,
        })
        del model
        torch.cuda.empty_cache()
        print(f"{name}: {n_param:,} params, {ms:.2f} ms/batch ({ms/bs:.3f} ms/sample), {mem:.0f} MB peak")

    out = REPORT_DIR / "inference_bench.json"
    json.dump(rows, open(out, "w"), indent=2)
    print(f"\n[saved] {out}")
    print("\n=== Inference Speed Table ===")
    print(f"{'Model':<14} {'Params':>10} {'ms/batch':>10} {'ms/sample':>11} {'ms/well':>10} {'Mem MB':>9}")
    for r in sorted(rows, key=lambda x: x["ms_per_batch"]):
        print(f"{r['model']:<14} {r['params']:>10,} {r['ms_per_batch']:>10.3f} "
              f"{r['ms_per_sample']:>11.5f} {r['ms_per_well']:>10.2f} {r['peak_mem_mb']:>9.0f}")


if __name__ == "__main__":
    main()
