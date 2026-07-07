"""Multi-seed std validation — 3 seeds × GeoCfC-Pro fold0 only.

目的:为 Reviewer 1 给 reconstruction R² 的多 seed std。
3 seeds × 1 fold(fold 0)= 3 trainings ≈ 30 min wall on RTX 5080。
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [42, 100, 7]
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)


def run_one(seed: int, gpu: int):
    log = LOG_DIR / f"multiseed_lnn_v3a_seed{seed}.log"
    cmd = (
        f"CUDA_VISIBLE_DEVICES={gpu} PYTHONUNBUFFERED=1 "
        f"/mnt/data/yongan/envs/lnn-welllog/bin/python -u -m code.train_recon "
        f"--model lnn_v3a --epochs 12 --batch-size 512 --seq-len 64 "
        f"--tag seed{seed} --fold-id 0 --n-folds 3 "
        f"--use-warmup --use-ema --use-quantile --seed {seed} > {log} 2>&1 &"
    )
    subprocess.Popen(cmd, shell=True, cwd=str(ROOT))
    return log


if __name__ == "__main__":
    print("[*] launching 3 seeds × fold 0 on cuda 0/1/2 ...")
    for i, seed in enumerate(SEEDS):
        log = run_one(seed, gpu=i)
        print(f"  seed {seed} → cuda:{i}, log {log}")
    print("[*] all launched. Check logs/ for progress.")
