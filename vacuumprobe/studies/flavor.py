"""
Study: the Schwinger flavor hierarchy — and why constituent masses matter.

Pure math, no simulation: evaluates exp(-pi m^2/kappa) for u, d, s, c
with both bare (current) and constituent masses. With bare masses the
formula predicts almost NO strangeness suppression (s/u = 0.87) — the
README's textbook story only works with constituent masses, where
s/u ~ 0.30 emerges and charm lands ~17 orders of magnitude down.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from ..config import SchwingerParams
from ..particles import CONSTITUENT_MASSES
from ..plotstyle import COLORS, brand, style_ax
from ..schwinger import SchwingerProducer
from .runner import save_study

BARE_MASSES = {"u": 0.0022, "d": 0.0047, "s": 0.095, "c": 1.27}


def run(args) -> None:
    producer = SchwingerProducer(SchwingerParams(), np.random.default_rng(0))
    kappa = producer.kappa_gev2

    flavors = ["u", "d", "s", "c"]
    x = np.arange(len(flavors))

    def weights(masses):
        w = np.array([np.exp(-np.pi * masses[f] ** 2 / kappa)
                      for f in flavors])
        return w / w[0]

    w_bare = weights(BARE_MASSES)
    w_con = weights(CONSTITUENT_MASSES)

    s1 = COLORS["s1"]
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.bar(x - 0.2, w_bare, width=0.4, facecolor="none", edgecolor=s1,
           linewidth=1.5, linestyle=(0, (3, 2)))
    ax.bar(x + 0.2, w_con, width=0.4, facecolor=s1, alpha=0.35)
    ax.bar(x + 0.2, w_con, width=0.4, facecolor="none", edgecolor=s1,
           linewidth=1.5)
    ax.set_yscale("log")
    ax.set_ylim(1e-19, 3e3)
    ax.set_xlim(-0.55, 4.9)
    ax.set_xticks(x)
    ax.set_xticklabels([
        f"{f}\n{BARE_MASSES[f]*1000:.4g} / {CONSTITUENT_MASSES[f]*1000:.0f}"
        for f in flavors
    ])

    # Per-bar value labels; the u pair (both = 1 by construction) instead
    # carries the series direct labels.
    for xi, (wb, wc) in enumerate(zip(w_bare, w_con)):
        if xi == 0:
            continue
        ax.annotate(f"{wb:.2g}", (xi - 0.2, wb), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=9, color=COLORS["ink2"])
        ax.annotate(f"{wc:.2g}", (xi + 0.2, wc), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=9.5, color=s1, fontweight="semibold")
    ax.annotate("bare\n(current)", (x[0] - 0.2, w_bare[0]), xytext=(0, 4),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=9.5, color=COLORS["ink2"], linespacing=1.3)
    ax.annotate("constituent\n(simulation)", (x[0] + 0.2, w_con[0] * 12),
                xytext=(0, 4), textcoords="offset points", ha="center",
                va="bottom", fontsize=9.5, color=s1, linespacing=1.3,
                fontweight="semibold")

    # The bare equation, house-style: plain ink, no box
    ax.annotate(r"$P \,\propto\, e^{-\pi m_q^2/\kappa}$,   "
                rf"$\kappa = {kappa:.3f}$ GeV$^2$",
                xy=(0.98, 0.965), xycoords="axes fraction", ha="right",
                va="top", fontsize=12.5, color=COLORS["ink"])

    # Punchline, inline in ink in the right-hand margin column
    c_exp = int(np.floor(np.log10(w_con[3])))
    ax.annotate(
        "bare masses:  $s/u$ = {:.2f}\nalmost no suppression\n\n"
        "constituent:  $s/u$ = {:.2f}\nthe phenomenological value\n\n"
        "charm:  $\\sim 10^{{{}}}$\nnever produced\nfrom the vacuum".format(
            w_bare[2], w_con[2], c_exp),
        xy=(3.55, 1e-9), xycoords="data", ha="left", va="center",
        fontsize=11.5, color=COLORS["ink"], linespacing=1.5)

    style_ax(ax, "Quark flavor — bare / constituent mass (MeV)",
             "Production weight relative to u",
             "Schwinger flavor hierarchy: why constituent masses matter")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    brand(fig, note=f"closed-form Schwinger weights - "
                    f"kappa = {kappa:.3f} GeV^2 - no simulation")

    payload = {
        "kappa_gev2": kappa,
        "bare_masses_gev": BARE_MASSES,
        "constituent_masses_gev": dict(CONSTITUENT_MASSES),
        "weights_bare": {f: float(w) for f, w in zip(flavors, w_bare)},
        "weights_constituent": {f: float(w) for f, w in zip(flavors, w_con)},
    }
    save_study("flavor_hierarchy", fig, payload, args.output)
