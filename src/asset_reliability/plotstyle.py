"""Shared chart style: thin lines, recessive grid, a fixed 3-colour categorical order."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]   # blue, orange, aqua (fixed order)
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"


def new_axes(title: str, xlabel: str, ylabel: str, figsize=(7, 4)):
    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    ax.set_title(title, loc="left", color=TEXT, fontsize=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)
    return fig, ax


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
