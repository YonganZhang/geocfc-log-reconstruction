"""Fig 7: corrected parameter-footprint and SSOT ablation summary."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ssot import FIGURES, table1, table2
from _style import ALIGN, MODEL_COLOR, normalize_fonts, panel_label


recon = table1().copy()
cls = table2().copy()

fig = plt.figure(figsize=(7.2, 3.5))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.0], wspace=0.42)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[0, 2])

ordered = recon.sort_values("params_k")
y = np.arange(len(ordered))
ax_a.barh(y, ordered["params_k"], color=[MODEL_COLOR.get(m, ALIGN["neutral"]) for m in ordered["model"]],
          edgecolor="black", linewidth=0.35)
ax_a.set_yticks(y)
ax_a.set_yticklabels(ordered["display"])
ax_a.set_xlabel(r"Parameters ($10^3$)")
ax_a.grid(axis="x", alpha=0.24, linewidth=0.45)
panel_label(ax_a, "a")

geo = recon.loc[recon["display"] == "GeoCfC"].iloc[0]
baselines = recon[recon["display"].isin(["Informer", "Autoformer", "Transformer", "LSTM", "BiLSTM"])]
ratio = baselines.assign(params_ratio=baselines["params"] / geo["params"]).sort_values("params_ratio")
ax_b.barh(np.arange(len(ratio)), ratio["params_ratio"],
          color=[MODEL_COLOR.get(m, ALIGN["neutral"]) for m in ratio["model"]],
          edgecolor="black", linewidth=0.35)
ax_b.axvline(1, color="#111111", linestyle="--", linewidth=0.8)
ax_b.set_yticks(np.arange(len(ratio)))
ax_b.set_yticklabels(ratio["display"])
ax_b.set_xlabel("Parameter multiple vs GeoCfC")
ax_b.grid(axis="x", alpha=0.24, linewidth=0.45)
panel_label(ax_b, "b")

triad = recon[recon["display"].isin(["GeoCfC", "GeoCfC-T", "LNN plain"])].copy()
triad = triad.set_index("display").loc[["LNN plain", "GeoCfC-T", "GeoCfC"]].reset_index()
cls_triad = cls[cls["display"].isin(["GeoCfC", "GeoCfC-T", "LNN plain"])].set_index("display")
x = np.arange(len(triad))
ax_c.plot(x, triad["blind_r2"], marker="o", color=ALIGN["geocfc"], linewidth=1.5, label="R2")
ax_c2 = ax_c.twinx()
ax_c2.plot(x, [cls_triad.loc[d, "accuracy"] for d in triad["display"]],
           marker="s", color=ALIGN["attention"], linewidth=1.4, label="Accuracy")
ax_c.set_xticks(x)
ax_c.set_xticklabels(triad["display"], rotation=35, ha="right")
ax_c.set_ylabel(r"Reconstruction $R^2$", color=ALIGN["geocfc"])
ax_c2.set_ylabel("Classification accuracy", color=ALIGN["attention"])
ax_c.tick_params(axis="y", labelcolor=ALIGN["geocfc"])
ax_c2.tick_params(axis="y", labelcolor=ALIGN["attention"])
ax_c.grid(axis="y", alpha=0.24, linewidth=0.45)
panel_label(ax_c, "c")

out = FIGURES / "fig7_engineering"
normalize_fonts(fig)
fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
print(f"[saved] {out.with_suffix('.png')}")
print(f"[saved] {out.with_suffix('.pdf')}")
