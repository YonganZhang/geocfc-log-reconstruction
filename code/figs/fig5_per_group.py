"""Fig 5: stratigraphic-group GeoCfC reconstruction metrics from SSOT."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ssot import FIGURES, group_metrics
from _style import ALIGN, normalize_fonts, panel_label


df = group_metrics()
plot_df = df.sort_values("r2", ascending=True).reset_index(drop=True)
plot_df["r2_clipped"] = plot_df["r2"].clip(lower=-0.8)

fig = plt.figure(figsize=(7.2, 3.5))
gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.36)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])

y = np.arange(len(plot_df))
colors = [ALIGN["highlight"] if "NORDLAND" in g else ALIGN["geocfc"] for g in plot_df["GROUP"]]
ax_a.barh(y, plot_df["r2_clipped"], color=colors, edgecolor="black", linewidth=0.35)
ax_a.axvline(0, color="#111111", linewidth=0.7)
ax_a.set_yticks(y)
ax_a.set_yticklabels([g.replace(" GP.", "").title() for g in plot_df["GROUP"]])
ax_a.set_xlabel(r"GeoCfC $R^2$")
ax_a.set_xlim(-0.85, 0.9)
ax_a.grid(axis="x", alpha=0.24, linewidth=0.45)
for i, row in plot_df.iterrows():
    label = f"{row['r2']:.2f}"
    if row["r2"] < row["r2_clipped"]:
        xpos, ha = -0.72, "left"
    else:
        xpos = row["r2_clipped"] + (0.03 if row["r2_clipped"] >= 0 else -0.03)
        ha = "left" if row["r2_clipped"] >= 0 else "right"
    ax_a.text(xpos, i, label, va="center", ha=ha, fontsize=7)
panel_label(ax_a, "a")

mae_df = df.sort_values("mae", ascending=True).reset_index(drop=True)
y2 = np.arange(len(mae_df))
ax_b.barh(y2, mae_df["mae"], color=ALIGN["attention"], edgecolor="black", linewidth=0.35, alpha=0.82)
ax_b.set_yticks(y2)
ax_b.set_yticklabels([g.replace(" GP.", "").title() for g in mae_df["GROUP"]])
ax_b.set_xlabel("GeoCfC MAE (us/m)")
ax_b.grid(axis="x", alpha=0.24, linewidth=0.45)
for i, row in mae_df.iterrows():
    ax_b.text(row["mae"] + 0.25, i, f"{row['mae']:.1f}", va="center", ha="left", fontsize=7)
panel_label(ax_b, "b")

out_csv = FIGURES / "fig5_group_metrics_ssot.csv"
df.to_csv(out_csv, index=False)
out = FIGURES / "fig5_per_group"
normalize_fonts(fig)
fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
print(f"[saved] {out_csv}")
print(f"[saved] {out.with_suffix('.png')}")
print(f"[saved] {out.with_suffix('.pdf')}")
