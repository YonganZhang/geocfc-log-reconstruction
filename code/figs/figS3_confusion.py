"""Fig S3: classification ranking summary from SSOT.

The previous confusion-matrix script depended on legacy per-sample prediction
files that are not part of the confirmed SSOT. This replacement uses only
table2_classification.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ssot import FIGURES, table2
from _style import ALIGN, MODEL_COLOR, normalize_fonts, panel_label


df = table2().sort_values("rank").reset_index(drop=True)

fig = plt.figure(figsize=(7.2, 3.5))
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.34)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])

x = np.arange(len(df))
ax_a.bar(x, df["accuracy"], color=[MODEL_COLOR.get(m, ALIGN["neutral"]) for m in df["model"]],
         edgecolor=["black" if d == "GeoCfC" else "none" for d in df["display"]],
         linewidth=[1.3 if d == "GeoCfC" else 0 for d in df["display"]])
ax_a.set_xticks(x)
ax_a.set_xticklabels(df["display"], rotation=42, ha="right")
ax_a.set_ylabel("Blind test accuracy")
ax_a.set_ylim(0.62, 0.715)
ax_a.grid(axis="y", alpha=0.24, linewidth=0.45)
panel_label(ax_a, "a")

ax_b.scatter(df["params_k"], df["accuracy"],
             s=70, color=[MODEL_COLOR.get(m, ALIGN["neutral"]) for m in df["model"]],
             edgecolor=["black" if d == "GeoCfC" else "none" for d in df["display"]],
             linewidth=[1.2 if d == "GeoCfC" else 0 for d in df["display"]])
for _, row in df.iterrows():
    if row["display"] in {"GeoCfC", "Autoformer", "Informer", "GeoCfC-T", "LNN plain"}:
        ax_b.text(row["params_k"] + 8, row["accuracy"] + 0.001, row["display"], fontsize=7)
ax_b.set_xlabel("Parameters (x10^3)")
ax_b.set_ylabel("Blind test accuracy")
ax_b.set_xlim(40, 690)
ax_b.set_ylim(0.62, 0.715)
ax_b.grid(alpha=0.24, linewidth=0.45)
panel_label(ax_b, "b")

out = FIGURES / "figS3_confusion"
normalize_fonts(fig)
fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
print(f"[saved] {out.with_suffix('.png')}")
print(f"[saved] {out.with_suffix('.pdf')}")
