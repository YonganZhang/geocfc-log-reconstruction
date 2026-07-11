"""Fig 3: reconstruction ranking and parameter Pareto plot from SSOT."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ssot import FIGURES, table1
from _style import ALIGN, MODEL_COLOR, normalize_fonts, panel_label


df = table1().sort_values("rank").reset_index(drop=True)

fig = plt.figure(figsize=(7.2, 3.5))
gs = fig.add_gridspec(1, 2, width_ratios=[1.28, 1.0], wspace=0.58)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])

x = np.arange(len(df))
colors = [MODEL_COLOR.get(m, ALIGN["neutral"]) for m in df["model"]]
edges = ["black" if m.startswith("GeoCfC") and "T" not in m else "none" for m in df["model"]]
linewidths = [1.4 if e == "black" else 0 for e in edges]

ax_a.bar(x, df["blind_r2"], color=colors, edgecolor=edges, linewidth=linewidths, zorder=2)
ax_a2 = ax_a.twinx()
ax_a2.plot(x, df["mae"], color="#333333", marker="o", markersize=3.4, linewidth=0.9, zorder=3)
ax_a.set_ylabel(r"Blind-test $R^2$")
ax_a2.set_ylabel("MAE", labelpad=7)
ax_a.set_ylim(0.78, 0.87)
ax_a2.set_ylim(7.2, 9.6)
ax_a.set_xticks(x)
ax_a.set_xticklabels(df["display"], rotation=42, ha="right")
ax_a.grid(axis="y", alpha=0.25, linewidth=0.5, zorder=1)
panel_label(ax_a, "a")

for _, row in df.iterrows():
    marker = "o"
    fam = "lnn"
    if row["display"] in {"Informer", "Autoformer", "Transformer"}:
        marker = "s"; fam = "attention"
    elif row["display"] in {"LSTM", "BiLSTM", "RNN", "GRU"}:
        marker = "D"; fam = "recurrent"
    if row["display"] == "GeoCfC":
        marker = "*"; fam = "geocfc"
    ax_b.scatter(row["params_k"], row["blind_r2"],
                 s=95 if row["display"] == "GeoCfC" else 42,
                 marker=marker,
                 color=MODEL_COLOR.get(row["model"], ALIGN["neutral"]),
                 edgecolor="black" if row["display"] == "GeoCfC" else "none",
                 linewidth=1.1 if row["display"] == "GeoCfC" else 0,
                 zorder=4 if fam == "geocfc" else 3)

pts = df.sort_values("params_k")
pareto = []
best = -np.inf
for _, row in pts.iterrows():
    if row["blind_r2"] > best:
        pareto.append((row["params_k"], row["blind_r2"]))
        best = row["blind_r2"]
ax_b.plot([p for p, _ in pareto], [r for _, r in pareto],
          linestyle="--", color=ALIGN["geocfc"], linewidth=1.2, alpha=0.65)

for _, row in df.iterrows():
    if row["display"] in {"GeoCfC", "Informer"}:
        ax_b.text(row["params_k"] + 9, row["blind_r2"] + 0.0008,
                  row["display"], fontsize=7)

ax_b.set_xlabel(r"Parameters ($10^3$)")
ax_b.set_ylabel(r"Blind-test $R^2$", labelpad=6)
ax_b.set_xlim(40, 690)
ax_b.set_ylim(0.78, 0.87)
ax_b.grid(alpha=0.25, linewidth=0.5)
panel_label(ax_b, "b")

out = FIGURES / "fig3_reconstruction"
normalize_fonts(fig)
fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
print(f"[saved] {out.with_suffix('.png')}")
print(f"[saved] {out.with_suffix('.pdf')}")
