"""Fig 6: corrected reconstruction/classification rankings from SSOT."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ssot import FIGURES, table1, table2
from _style import ALIGN, MODEL_COLOR, normalize_fonts, panel_label


recon = table1().sort_values("rank").head(6)
cls = table2().sort_values("rank").head(6)

fig = plt.figure(figsize=(7.2, 3.5))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 0.95], wspace=0.42)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[0, 2])

for ax, df, metric, ylabel, letter in [
    (ax_a, recon, "blind_r2", r"Reconstruction $R^2$", "a"),
    (ax_b, cls, "accuracy", "Classification accuracy", "b"),
]:
    x = np.arange(len(df))
    colors = [MODEL_COLOR.get(m, ALIGN["neutral"]) for m in df["model"]]
    edges = ["black" if d == "GeoCfC" else "none" for d in df["display"]]
    ax.bar(x, df[metric], color=colors, edgecolor=edges, linewidth=[1.3 if e == "black" else 0 for e in edges])
    ax.set_xticks(x)
    ax.set_xticklabels(df["display"], rotation=42, ha="right")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.24, linewidth=0.45)
    lo, hi = df[metric].min(), df[metric].max()
    pad = (hi - lo) * 0.35
    ax.set_ylim(lo - pad, hi + pad * 0.25)
    panel_label(ax, letter)

triad = table1()[table1()["display"].isin(["GeoCfC", "GeoCfC-T", "LNN plain"])].copy()
triad = triad.set_index("display").loc[["LNN plain", "GeoCfC-T", "GeoCfC"]].reset_index()
x = np.arange(len(triad))
ax_c.plot(x, triad["blind_r2"], marker="o", color=ALIGN["geocfc"], linewidth=1.6)
ax_c.set_xticks(x)
ax_c.set_xticklabels(triad["display"], rotation=35, ha="right")
ax_c.set_ylabel(r"Reconstruction $R^2$")
ax_c.set_ylim(0.838, 0.858)
ax_c.grid(axis="y", alpha=0.24, linewidth=0.45)
panel_label(ax_c, "c")

out = FIGURES / "fig6_dissociation"
normalize_fonts(fig)
fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
print(f"[saved] {out.with_suffix('.png')}")
print(f"[saved] {out.with_suffix('.pdf')}")
