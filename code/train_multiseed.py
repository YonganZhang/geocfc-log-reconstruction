"""Multi-seed std validation — 3 seeds × GeoCfC-Pro fold0 only.

目的:为 Reviewer 1 给 reconstruction R² 的多 seed std。
3 seeds × 1 fold(fold 0)= 3 trainings ≈ 30 min wall on RTX 5080。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [42, 100, 7]
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)


def run_one(seed: int, gpu: int):
    log = LOG_DIR / f"multiseed_lnn_v3a_seed{seed}.log"
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "code.train_recon",
        "--model",
        "lnn_v3a",
        "--epochs",
        "12",
        "--batch-size",
        "512",
        "--seq-len",
        "64",
        "--tag",
        f"seed{seed}",
        "--fold-id",
        "0",
        "--n-folds",
        "3",
        "--use-warmup",
        "--use-ema",
        "--use-quantile",
        "--seed",
        str(seed),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    with log.open("w") as stream:
        subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return log


if __name__ == "__main__":
    print("[*] launching 3 seeds × fold 0 on cuda 0/1/2 ...")
    for i, seed in enumerate(SEEDS):
        log = run_one(seed, gpu=i)
        print(f"  seed {seed} → cuda:{i}, log {log}")
    print("[*] all launched. Check logs/ for progress.")
