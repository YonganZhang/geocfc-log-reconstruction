"""Fig 2: map context and reconstruction-only GeoCfC DTC curve evidence.

This figure intentionally does not show the GeoCfC network architecture
or the auxiliary task. Fig. 1 owns the architecture, and Fig. 2 is scoped
to the map context and DTC reconstruction curves.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ssot import FIGURES, choose_recon_well, mae, r2_score, table4
from _style import ALIGN, normalize_fonts, panel_label


ROOT = Path(__file__).resolve().parents[2]
MAP_IMAGE = ROOT / "figures" / "assets" / "force2020_north_sea_map.jpg"


def _plot_map(ax) -> None:
    img = mpimg.imread(MAP_IMAGE)
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("#111111")
    panel_label(ax, "a", x=-0.10, y=1.01)


def _select_zoom_windows(df, n_windows: int = 2) -> list[tuple[float, float]]:
    work = df.copy()
    work["abs_error"] = (work["GeoCfC_pred"] - work["DTC_true"]).abs()
    window = max(120, min(360, len(work) // 8))
    rolling = (
        work["abs_error"]
        .rolling(window, min_periods=max(30, window // 5), center=True)
        .mean()
        .fillna(work["abs_error"].mean())
    )
    centers: list[float] = []
    for idx in rolling.sort_values(ascending=False).index:
        depth = float(work.loc[idx, "DEPTH_MD"])
        if all(abs(depth - center) > 260 for center in centers):
            centers.append(depth)
        if len(centers) == n_windows:
            break
    return [(center - 90, center + 90) for center in sorted(centers)]


def _plot_reconstruction_panel(fig, spec, df) -> None:
    inner = spec.subgridspec(
        3,
        2,
        width_ratios=[0.68, 1.0],
        height_ratios=[1.0, 1.0, 1.0],
        wspace=0.22,
        hspace=0.30,
    )
    ax_main = fig.add_subplot(inner[:, 0])
    ax_zoom1 = fig.add_subplot(inner[0, 1])
    ax_zoom2 = fig.add_subplot(inner[1, 1])
    ax_zoom3 = fig.add_subplot(inner[2, 1])

    true_color = "#222222"
    pred_color = ALIGN["geocfc"]
    ax_main.plot(df["DTC_true"], df["DEPTH_MD"], color=true_color, linewidth=0.56, alpha=0.92, label="Measured")
    ax_main.plot(df["GeoCfC_pred"], df["DEPTH_MD"], color=pred_color, linewidth=0.72, alpha=0.96, label="GeoCfC")
    ax_main.invert_yaxis()
    ax_main.set_xlabel("DTC (us/m)")
    ax_main.set_ylabel("Depth (m)")
    ax_main.grid(alpha=0.22, linewidth=0.45)
    ax_main.legend(loc="lower right", frameon=False, handlelength=1.8, borderaxespad=0.25)
    panel_label(ax_main, "b", x=-0.15, y=1.01)

    windows = _select_zoom_windows(df, n_windows=2)
    zmax = float(df["DEPTH_MD"].max())
    windows.append((zmax - 180, zmax - 20))
    colors = ["#4169E1", "#2A9D8F", "#8A2BE2"]
    x_left, x_right = ax_main.get_xlim()
    for idx, (ax, (z0, z1), color) in enumerate(zip([ax_zoom1, ax_zoom2, ax_zoom3], windows, colors)):
        sub = df[(df["DEPTH_MD"] >= z0) & (df["DEPTH_MD"] <= z1)]
        ax.plot(sub["DTC_true"], sub["DEPTH_MD"], color=true_color, linewidth=0.88, alpha=0.90)
        ax.plot(sub["GeoCfC_pred"], sub["DEPTH_MD"], color=pred_color, linewidth=1.02, alpha=0.95)
        ax.invert_yaxis()
        ax.set_xlabel("DTC (us/m)" if idx == 2 else "")
        ax.set_ylabel("Depth (m)", labelpad=2)
        ax.grid(alpha=0.22, linewidth=0.45)
        ax.tick_params(axis="both", labelsize=7)

        ax_main.axhspan(z0, z1, color=color, alpha=0.10, linewidth=0)
        ax_main.hlines([z0, z1], x_left, x_right, colors=color, linestyles="--", linewidth=0.8)
        ax_main.text(
            x_left + 0.04 * (x_right - x_left),
            (z0 + z1) / 2,
            f"Z{idx + 1}",
            color=color,
            fontsize=7,
            fontweight="bold",
            va="center",
            ha="left",
        )


def main() -> None:
    if not MAP_IMAGE.exists():
        raise FileNotFoundError(MAP_IMAGE)

    well = choose_recon_well()
    df_all = table4(usecols=["WELL", "DEPTH_MD", "GROUP", "DTC_true", "GeoCfC_pred"])
    df = df_all[df_all["WELL"] == well].sort_values("DEPTH_MD").reset_index(drop=True)

    fig = plt.figure(figsize=(7.2, 4.05))
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[0.78, 1.82],
        left=0.050,
        right=0.990,
        top=0.950,
        bottom=0.125,
        wspace=0.24,
    )
    _plot_map(fig.add_subplot(gs[0, 0]))
    _plot_reconstruction_panel(fig, gs[0, 1], df)

    normalize_fonts(fig)
    out = FIGURES / "fig2_reconstruction_context"
    fig.savefig(out.with_suffix(".png"), dpi=450, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(
        f"well={well} n={len(df)} "
        f"r2={r2_score(df['DTC_true'], df['GeoCfC_pred']):.4f} "
        f"mae={mae(df['DTC_true'], df['GeoCfC_pred']):.2f}"
    )
    print(f"[saved] {out.with_suffix('.png')}")
    print(f"[saved] {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
