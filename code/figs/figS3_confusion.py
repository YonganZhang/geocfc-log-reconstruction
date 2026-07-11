"""Fig S3: GeoCfC blind-test lithofacies confusion matrix.

Per-sample classification predictions were registered on 2026-07-08
(results/_final_confirmed_20260705/source_data/classification/GeoCfC.csv),
so this replaces the earlier ranking-summary placeholder with a real
row-normalized (recall) confusion matrix over all 122,397 blind-test samples.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ssot import FIGURES, classification_predictions
from _style import normalize_fonts, panel_label

MODEL = "GeoCfC (full model)"


def _confusion_matrix() -> tuple[np.ndarray, list[str], list[str], np.ndarray, float]:
    df = classification_predictions(MODEL)
    true_counts = df["true_label"].value_counts()
    row_order = true_counts.index.tolist()
    row_names = [df.loc[df["true_label"] == c, "true_name"].iloc[0] for c in row_order]

    # A prediction can land on a class code that is never a true label in
    # this blind-test well set (e.g. Basement, predicted once but never
    # true). Keep those as extra columns so no predicted sample is silently
    # dropped from the displayed matrix, even though they contribute a
    # zero-support row's worth of nothing to recall.
    pred_only = [c for c in df["pred_label"].unique() if c not in row_order]
    col_order = row_order + sorted(pred_only)
    col_names = row_names + [df.loc[df["pred_label"] == c, "pred_name"].iloc[0] for c in pred_only]

    cm = pd.crosstab(df["true_label"], df["pred_label"]).reindex(
        index=row_order, columns=col_order, fill_value=0
    )
    support = true_counts.reindex(row_order).to_numpy()
    normed = cm.values / support[:, None]
    diag = cm[row_order].values if pred_only else cm.values
    overall_acc = float(np.trace(diag) / support.sum())
    assert support.sum() == len(df), "support should cover every blind-test sample"
    return normed, row_names, col_names, support, overall_acc


def main() -> None:
    normed, row_names, col_names, support, overall_acc = _confusion_matrix()
    n_rows, n_cols = len(row_names), len(col_names)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(6.4 * n_cols / max(n_rows, 1), 5.6))
    im = ax.imshow(normed, cmap="Blues", vmin=0, vmax=1, aspect="auto")

    for i in range(n_rows):
        for j in range(n_cols):
            val = normed[i, j]
            if val < 0.01:
                continue
            color = "white" if val > 0.6 else "#222222"
            ax.text(j, i, f"{val * 100:.0f}", ha="center", va="center", fontsize=6.4, color=color)

    labels = [f"{name}\n(n={sup:,})" for name, sup in zip(row_names, support)]
    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels(col_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_xlabel("GeoCfC predicted lithology")
    ax.set_ylabel("Reference lithology (blind test, n = support)")
    ax.set_xticks(np.arange(n_cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Row-normalized fraction (recall)")
    panel_label(ax, "a", x=-0.30, y=1.02)

    fig.subplots_adjust(left=0.30, right=0.97, top=0.97, bottom=0.20)
    normalize_fonts(fig)

    out = FIGURES / "figS3_confusion"
    fig.savefig(out.with_suffix(".png"), dpi=380, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")

    print(f"rows={n_rows} cols={n_cols} total_n={support.sum()} overall_accuracy={overall_acc:.4f}")
    print(f"[saved] {out.with_suffix('.png')}")
    print(f"[saved] {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
