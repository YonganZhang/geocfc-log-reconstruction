"""Fig 4: lithofacies classification -- measured logs, reference lithology,
and GeoCfC predicted lithology for a representative FORCE 2020 blind-test well.

Per-sample classification predictions were registered on 2026-07-08
(results/_final_confirmed_20260705/source_data/classification/), so this
figure now shows the direct predicted-vs-true comparison instead of only the
input-label structure of the task.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ssot import FIGURES, choose_cls_well, classification_predictions
from _style import normalize_fonts, panel_label

MODEL = "GeoCfC (full model)"
CURVES = ["GR", "RDEP", "RHOB", "NPHI", "DTC", "PEF"]

PALETTE = {
    "Sandstone": "#FFC107",
    "Sand/shale": "#F6A623",
    "Shale": "#E64A19",
    "Marl": "#B9855A",
    "Dolomite": "#388E3C",
    "Limestone": "#7CB342",
    "Chalk": "#A5D6A7",
    "Anhydrite": "#8E7CC3",
    "Halite": "#B0BEC5",
    "Coal": "#4E342E",
    "Tuff": "#7E57C2",
}

CURVE_UNITS = {
    "GR": "API",
    "RDEP": "ohm m",
    "RHOB": "g/cm3",
    "NPHI": "v/v",
    "DTC": "us/m",
    "PEF": "b/e",
}

CURVE_COLORS = {
    "GR": "#C62828",
    "RDEP": "#1565C0",
    "RHOB": "#0277BD",
    "NPHI": "#6A1B9A",
    "DTC": "#2E7D32",
    "PEF": "#EF6C00",
}


def _depth_edges(depth: np.ndarray) -> np.ndarray:
    mid = (depth[:-1] + depth[1:]) / 2.0
    first = depth[0] - (mid[0] - depth[0])
    last = depth[-1] + (depth[-1] - mid[-1])
    return np.concatenate([[first], mid, [last]]).astype(float)


def _robust_xlim(values: pd.Series, q_lo: float = 0.01, q_hi: float = 0.99) -> tuple[float, float]:
    v = pd.to_numeric(values, errors="coerce").replace([-9999, -999.25, 9999, 999.25], np.nan)
    v = v[np.isfinite(v)]
    lo, hi = np.quantile(v, [q_lo, q_hi])
    pad = max((hi - lo) * 0.05, 1e-6)
    return float(lo - pad), float(hi + pad)


def _load_panel_data() -> tuple[pd.DataFrame, str, float, float]:
    well, top_depth, bottom_depth = choose_cls_well()
    df = classification_predictions(MODEL, extra_cols=tuple(CURVES))
    df = df[(df["WELL"] == well) & (df["DEPTH_MD"] >= top_depth) & (df["DEPTH_MD"] <= bottom_depth)].copy()
    df = df.sort_values("DEPTH_MD").reset_index(drop=True)
    df = df.dropna(subset=["DEPTH_MD", "true_name"])
    if df.empty:
        raise ValueError("No classification predictions available for the selected Fig. 4 interval.")
    return df, well, top_depth, bottom_depth


def _style_track(ax, frame_color: str = "#2E7D32") -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(frame_color)
        spine.set_linewidth(0.75)
    ax.grid(True, color="#CFCFCF", alpha=0.42, linewidth=0.34)
    ax.tick_params(axis="x", top=True, labeltop=False, bottom=False, labelbottom=False, length=2, pad=1)
    ax.tick_params(axis="y", length=2)


def _draw_curve_track(ax, df: pd.DataFrame, curve: str) -> None:
    color = CURVE_COLORS[curve]
    x = pd.to_numeric(df[curve], errors="coerce").replace([-9999, -999.25, 9999, 999.25], np.nan)
    depth = df["DEPTH_MD"].to_numpy(dtype=float)

    if curve == "RDEP":
        ax.set_xscale("log")
        lo, hi = _robust_xlim(x)
        lo = max(lo, 0.1)
    else:
        lo, hi = _robust_xlim(x)

    ax.plot(x, depth, color=color, linewidth=0.62, alpha=0.96)
    if curve == "GR":
        ax.fill_betweenx(depth, lo, x, color=color, alpha=0.18, linewidth=0)
    ax.set_xlim(lo, hi)
    ax.set_xlabel(f"{curve}\n({CURVE_UNITS[curve]})", color=color, fontsize=8, labelpad=6)
    ax.xaxis.set_label_position("top")
    if curve == "RDEP":
        ax.set_xticks([1, 3, 10])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    else:
        ax.set_xticks(np.linspace(lo, hi, 3))
    _style_track(ax)


def _draw_lithology_strip(ax, df: pd.DataFrame, order: list[str], column: str, title: str) -> None:
    depth = df["DEPTH_MD"].to_numpy(dtype=float)
    codes = df[column].map({label: i for i, label in enumerate(order)}).to_numpy(dtype=float)
    cmap = mcolors.ListedColormap([PALETTE[label] for label in order])
    norm = mcolors.BoundaryNorm(np.arange(-0.5, len(order) + 0.5), cmap.N)
    ax.pcolormesh([0, 1], _depth_edges(depth), codes.reshape(-1, 1), cmap=cmap, norm=norm, shading="flat")
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelleft=False, length=0)
    ax.set_xlabel(title, fontsize=8, labelpad=6)
    ax.xaxis.set_label_position("top")
    _style_track(ax)


def _draw_mismatch_column(ax, df: pd.DataFrame) -> None:
    depth = df["DEPTH_MD"].to_numpy(dtype=float)
    mismatch = (df["true_name"] != df["pred_name"]).to_numpy()
    ax.set_xlim(0, 1)
    ax.set_ylim(depth.max(), depth.min())
    if mismatch.any():
        ax.scatter(
            np.full(mismatch.sum(), 0.5),
            depth[mismatch],
            marker="_",
            s=10,
            linewidths=0.9,
            color="#111111",
        )
    ax.set_xticks([])
    ax.tick_params(axis="y", labelleft=False, length=0)
    ax.set_xlabel("Mis-\nmatch", fontsize=7.5, labelpad=6)
    ax.xaxis.set_label_position("top")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)


def main() -> None:
    df, well, top_depth, bottom_depth = _load_panel_data()
    present = [label for label in PALETTE if label in set(df["true_name"]) | set(df["pred_name"])]
    n_mismatch = int((df["true_name"] != df["pred_name"]).sum())
    acc_window = 1.0 - n_mismatch / len(df)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(7.2, 5.15))
    n_tracks = len(CURVES) + 3  # curves + reference strip + predicted strip + mismatch column
    width_ratios = [1.0] * len(CURVES) + [0.62, 0.62, 0.42]
    gs = fig.add_gridspec(1, n_tracks, width_ratios=width_ratios, wspace=0.045)

    axes = []
    for idx in range(n_tracks):
        share = axes[0] if axes else None
        axes.append(fig.add_subplot(gs[0, idx], sharey=share))

    for ax, curve in zip(axes[: len(CURVES)], CURVES):
        _draw_curve_track(ax, df, curve)

    _draw_lithology_strip(axes[len(CURVES)], df, present, "true_name", "Reference\nlithology")
    _draw_lithology_strip(axes[len(CURVES) + 1], df, present, "pred_name", "GeoCfC\npredicted")
    _draw_mismatch_column(axes[len(CURVES) + 2], df)

    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)

    axes[0].set_ylabel("Depth (m)")
    axes[0].invert_yaxis()
    axes[0].set_ylim(bottom_depth, top_depth)
    panel_label(axes[0], "a", x=-0.28, y=1.04)

    handles = [mpatches.Patch(color=PALETTE[label], label=label) for label in present]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=min(len(handles), 5),
        frameon=False,
        bbox_to_anchor=(0.5, 0.002),
        fontsize=7,
        handlelength=1.1,
        columnspacing=0.9,
    )
    fig.suptitle(f"Well {well}, {top_depth:.0f}-{bottom_depth:.0f} m", fontsize=8.5, y=0.965)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.885, bottom=0.145)
    normalize_fonts(fig)

    out = FIGURES / "fig4_facies_classification"
    fig.savefig(out.with_suffix(".png"), dpi=420, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(
        f"well={well} depth={top_depth:.2f}-{bottom_depth:.2f} n={len(df)} "
        f"classes={len(present)} window_accuracy={acc_window:.4f} mismatches={n_mismatch}"
    )
    print(f"[saved] {out.with_suffix('.png')}")
    print(f"[saved] {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
