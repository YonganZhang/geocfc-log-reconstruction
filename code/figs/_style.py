"""Nature 子刊投稿 figure 风格 boilerplate(GeoCfC paper)。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.2,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

ALIGN = {
    "geocfc":     "#E63946",   # warm red — 我们
    "attention":  "#1f77b4",   # cold blue — Informer/Autoformer/Transformer
    "recurrent":  "#ff7f0e",   # warm orange — LSTM/BiLSTM/RNN/GRU
    "lnn_other":  "#2A9D8F",   # teal — plain CfC / variants
    "highlight":  "#FFD166",   # gold — Nordland 等关键 group
    "neutral":    "#7f8c8d",   # grey
}

MODEL_COLOR = {
    "GeoCfC":          ALIGN["geocfc"],
    "GeoCfC (full model)": ALIGN["geocfc"],
    "LNN (plain)":     ALIGN["lnn_other"],
    "LNN":             ALIGN["lnn_other"],
    "GeoCfC-T":        ALIGN["lnn_other"],
    "Informer":        ALIGN["attention"],
    "Autoformer":      "#5DADE2",  # lighter blue
    "Transformer":     "#85C1E9",  # lighter blue
    "LSTM":            ALIGN["recurrent"],
    "BiLSTM":          "#F39C12",
    "RNN":             "#E67E22",
    "GRU":             "#D35400",
}


def panel_label(ax, letter, x=-0.10, y=1.06):
    """Nature-style bold lowercase panel label."""
    ax.text(x, y, letter, transform=ax.transAxes,
            fontsize=10, fontweight="bold", color="#111",
            va="bottom", ha="left")


def normalize_fonts(fig):
    """Keep data figures readable after journal-scale shrinking."""
    for text in fig.findobj(match=lambda x: hasattr(x, "get_fontsize")):
        size = text.get_fontsize()
        if len(text.get_text()) == 1 and text.get_text() in "abcdef":
            text.set_fontsize(max(size, 10))
            text.set_fontweight("bold")
        elif size < 7:
            text.set_fontsize(7)
