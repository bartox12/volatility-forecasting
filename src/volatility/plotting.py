"""Shared plotting style for all notebooks."""

from __future__ import annotations

import matplotlib.pyplot as plt

PALETTE = {
    "EWMA": "#8d99ae",
    "GARCH-n": "#83b0d6",
    "GARCH-t": "#1f6feb",
    "GJR-t": "#d6336c",
    "EGARCH-t": "#2f9e44",
    "HAR": "#e8590c",
    "proxy": "#adb5bd",
    "returns": "#495057",
}

CRISES = {
    "GFC": ("2008-09-01", "2009-06-30"),
    "COVID": ("2020-02-15", "2020-05-31"),
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "figure.figsize": (10, 4.2),
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.4,
            "legend.frameon": False,
        }
    )


def shade_crises(ax, labels: bool = False) -> None:
    """Shade the GFC and COVID drawdown windows on a time-series axis."""
    for name, (start, end) in CRISES.items():
        ax.axvspan(start, end, color="0.85", zorder=0)
        if labels:
            ax.text(start, ax.get_ylim()[1], f" {name}", va="top", fontsize=8, color="0.4")
