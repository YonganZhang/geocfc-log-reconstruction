"""Report trainable parameter counts using the actual FORCE category vocabulary."""
from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from code.dataio import load_blind, load_leaderboard, load_train
from code.models_dl import build
from code.train_recon import _prepare_recon


def main() -> None:
    train = load_train()
    blind = load_blind()
    leaderboard = load_leaderboard()
    _, category_sizes, numeric_features, _ = _prepare_recon(
        train, blind, leaderboard, target="DTC"
    )

    print(f"numeric_features={numeric_features} category_sizes={category_sizes}")
    for name in ("lnn", "lnn_v3a", "lnn_v3b", "lnn_v3d", "lnn_ultra"):
        model = build(name, numeric_features, category_sizes, head="reg")
        parameters = sum(parameter.numel() for parameter in model.parameters())
        print(f"{name:12s} {parameters:,}")


if __name__ == "__main__":
    main()
