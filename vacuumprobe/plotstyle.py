"""
House plotting style: one design system for every matplotlib figure.

Mirrors the docs-site identity (docs/index.html): STIX Two Text for text and
math, a mono face for the wordmark/run-stamp, a warm-neutral surface, and the
validated categorical palette (CVD-checked; see docs charts). Import COLORS /
SERIES and call apply_style() once, style_ax() per axes, brand() per figure.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from pathlib import Path

# ── Design tokens (light theme; PNGs render on paper/README surfaces) ───
COLORS = {
    # ink & chrome
    "ink":     "#14161c",   # primary text
    "ink2":    "#4d5462",   # secondary text / axis labels
    "muted":   "#848c9e",   # tick labels, de-emphasized annotations
    "grid":    "#e6e5de",   # hairline gridlines
    "axis":    "#c2c1b8",   # spines / baselines
    "surface": "#fcfcfa",   # axes background
    "page":    "#f7f7f4",   # figure background
    # categorical series (validated order — assign by entity, never cycle)
    "s1": "#2a78d6",        # blue
    "s2": "#eb6834",        # orange
    "s3": "#1baf7a",        # aqua
    "s4": "#eda100",        # yellow
    "s5": "#e87ba4",        # magenta
    # reserved roles
    "star":   "#d03b3b",    # STAR data points ONLY
    "accent": "#1c63c7",    # emphasis rules/arrows, not a data series
    "good":   "#0ca30c",    # validation-pass accents
    "ctrl":   "#7d8598",    # null-control channels (open markers)
    "band":   "#2a78d6",    # uncertainty bands (use alpha~0.12)
}

SERIES = [COLORS["s1"], COLORS["s2"], COLORS["s3"], COLORS["s4"], COLORS["s5"]]

# Collision systems keep fixed identities across every figure
SYSTEM_COLORS = {"pp": COLORS["s1"], "ee": COLORS["s3"], "heavy_ion": COLORS["s2"]}
SYSTEM_MARKERS = {"pp": "s", "ee": "^", "heavy_ion": "D"}
SYSTEM_LABELS = {"pp": "p+p", "ee": r"$e^+e^-$", "heavy_ion": "Au+Au"}

_SERIF = ["STIX Two Text", "STIXGeneral", "DejaVu Serif"]
_MONO = ["DejaVu Sans Mono", "Menlo", "monospace"]

FONT = dict(label=11.5, tick=10, legend=10, title=13, suptitle=15)
LEGEND_KW = dict(fontsize=FONT["legend"], frameon=False,
                 labelcolor=COLORS["ink2"], handlelength=1.6,
                 handletextpad=0.6, borderaxespad=0.4)
GRID_KW = dict(color=COLORS["grid"], linestyle="-", linewidth=0.8, alpha=1.0)


def apply_style() -> None:
    """Install the house rcParams (idempotent; call before building figures)."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": _SERIF,
        "font.monospace": _MONO,
        "mathtext.fontset": "stix",
        "text.color": COLORS["ink"],
        "figure.facecolor": COLORS["page"],
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.facecolor": COLORS["page"],
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.18,
        "axes.facecolor": COLORS["surface"],
        "axes.edgecolor": COLORS["axis"],
        "axes.linewidth": 1.0,
        "axes.labelcolor": COLORS["ink2"],
        "axes.labelsize": FONT["label"],
        "axes.titlesize": FONT["title"],
        "axes.titleweight": "semibold",
        "axes.titlecolor": COLORS["ink"],
        "axes.titlepad": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.axisbelow": True,
        "xtick.color": COLORS["axis"],
        "ytick.color": COLORS["axis"],
        "xtick.labelcolor": COLORS["muted"],
        "ytick.labelcolor": COLORS["muted"],
        "xtick.labelsize": FONT["tick"],
        "ytick.labelsize": FONT["tick"],
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "legend.frameon": False,
        "legend.fontsize": FONT["legend"],
        "figure.titlesize": FONT["suptitle"],
        "figure.titleweight": "semibold",
        "lines.linewidth": 2.0,
        "lines.markersize": 6.5,
        "errorbar.capsize": 2.5,
        "hatch.linewidth": 0.7,
    })


def style_ax(ax, xlabel=None, ylabel=None, title=None, grid=True) -> None:
    """Per-axes finishing: labels, left-aligned title, y-hairline grid."""
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FONT["label"], color=COLORS["ink2"])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FONT["label"], color=COLORS["ink2"])
    if title:
        ax.set_title(title, fontsize=FONT["title"], color=COLORS["ink"],
                     fontweight="semibold", loc="left")
    ax.tick_params(labelsize=FONT["tick"])
    if grid:
        ax.grid(axis="y", **GRID_KW)
        ax.set_axisbelow(True)


def zero_line(ax, y: float = 0.0) -> None:
    """The reference baseline (e.g. P = 0), drawn as a solid axis-tone rule."""
    ax.axhline(y, color=COLORS["axis"], linewidth=1.0, zorder=1)


def ref_line(ax, y: float, label: str | None = None, color: str | None = None,
             x: float = 0.985, va: str = "bottom") -> None:
    """A dashed reference level with a small right-aligned direct label."""
    c = color or COLORS["muted"]
    ax.axhline(y, color=c, linestyle=(0, (4, 4)), linewidth=1.2, zorder=2)
    if label:
        ax.annotate(label, xy=(x, y), xycoords=("axes fraction", "data"),
                    ha="right", va=va, fontsize=8.5, color=c,
                    xytext=(0, 2 if va == "bottom" else -2),
                    textcoords="offset points")


def brand(fig, note: str | None = None) -> None:
    """Wordmark (bottom-right) and an optional run-stamp (bottom-left)."""
    fig.text(0.99, 0.005, "V A C U U M · P R O B E",
             ha="right", va="bottom", fontsize=6.5,
             family="monospace", color=COLORS["muted"])
    if note:
        fig.text(0.01, 0.005, note, ha="left", va="bottom", fontsize=6.5,
                 family="monospace", color=COLORS["muted"])


def save(fig, path) -> None:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
