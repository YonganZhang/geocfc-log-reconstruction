"""Fig 4: GeoCfC blind-well reconstruction curves from SSOT table4."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ssot import FIGURES, choose_recon_well, mae, r2_score, table4
from _style import ALIGN, normalize_fonts, panel_label


df_all = table4(usecols=["WELL", "DEPTH_MD", "GROUP", "DTC_true", "GeoCfC_pred"])
well = choose_recon_well()
df = df_all[df_all["WELL"] == well].sort_values("DEPTH_MD").reset_index(drop=True)
df["abs_error"] = (df["GeoCfC_pred"] - df["DTC_true"]).abs()

fig = plt.figure(figsize=(7.2, 3.5))
gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.0, 1.0], wspace=0.34, hspace=0.32)
ax_main = fig.add_subplot(gs[:, 0])
ax_zoom1 = fig.add_subplot(gs[0, 1])
ax_zoom2 = fig.add_subplot(gs[1, 1])
ax_res = fig.add_subplot(gs[:, 2])

ax_main.plot(df["DTC_true"], df["DEPTH_MD"], color="#111111", linewidth=0.85, label="True")
ax_main.plot(df["GeoCfC_pred"], df["DEPTH_MD"], color=ALIGN["geocfc"], linewidth=0.85, label="GeoCfC")
ax_main.invert_yaxis()
ax_main.set_xlabel("DTC (us/m)")
ax_main.set_ylabel("Depth (m)")
ax_main.grid(alpha=0.22, linewidth=0.45)
ax_main.legend(loc="lower right", frameon=False)
panel_label(ax_main, "a")

window = max(120, min(360, len(df) // 8))
rolling = df["abs_error"].rolling(window, min_periods=40, center=True).mean().fillna(df["abs_error"].mean())
centers = []
for idx in rolling.sort_values(ascending=False).index:
    depth = float(df.loc[idx, "DEPTH_MD"])
    if all(abs(depth - c) > 250 for c in centers):
        centers.append(depth)
    if len(centers) == 2:
        break
centers = sorted(centers)

for ax, center, letter in zip([ax_zoom1, ax_zoom2], centers, ["b", "c"]):
    span = 90
    sub = df[(df["DEPTH_MD"] >= center - span) & (df["DEPTH_MD"] <= center + span)]
    ax.plot(sub["DTC_true"], sub["DEPTH_MD"], color="#111111", linewidth=1.2)
    ax.plot(sub["GeoCfC_pred"], sub["DEPTH_MD"], color=ALIGN["geocfc"], linewidth=1.1)
    ax.invert_yaxis()
    ax.set_xlabel("DTC (us/m)")
    ax.set_ylabel("Depth (m)")
    ax.grid(alpha=0.22, linewidth=0.45)
    panel_label(ax, letter)

residual = df["GeoCfC_pred"] - df["DTC_true"]
ax_res.hist(residual, bins=52, color=ALIGN["geocfc"], alpha=0.78, edgecolor="white", linewidth=0.25)
ax_res.axvline(0, color="#111111", linestyle="--", linewidth=0.9)
ax_res.set_xlabel("Residual (us/m)")
ax_res.set_ylabel("Count")
ax_res.grid(axis="y", alpha=0.22, linewidth=0.45)
panel_label(ax_res, "d")

print(f"well={well} n={len(df)} r2={r2_score(df['DTC_true'], df['GeoCfC_pred']):.4f} mae={mae(df['DTC_true'], df['GeoCfC_pred']):.2f}")
out = FIGURES / "fig4_recon_curves"
normalize_fonts(fig)
fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
print(f"[saved] {out.with_suffix('.png')}")
print(f"[saved] {out.with_suffix('.pdf')}")
