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
from ..schwinger import SchwingerProducer
from .runner import save_study, _style_ax, _LEGEND_KW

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

    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.bar(x - 0.2, w_bare, width=0.4, color="#9ecae1",
           label="bare (current) masses", edgecolor="white")
    ax.bar(x + 0.2, w_con, width=0.4, color="#08519c",
           label="constituent masses (used by the simulation)",
           edgecolor="white")
    ax.set_yscale("log")
    ax.set_ylim(1e-19, 30)
    ax.set_xticks(x)
    ax.set_xticklabels([
        f"{f}\n{BARE_MASSES[f]*1000:.4g} / {CONSTITUENT_MASSES[f]*1000:.0f} MeV"
        for f in flavors
    ])

    for xi, (wb, wc) in enumerate(zip(w_bare, w_con)):
        ax.annotate(f"{wb:.2g}", (xi - 0.2, wb), ha="center", va="bottom",
                    fontsize=9, color="#3182bd")
        ax.annotate(f"{wc:.2g}", (xi + 0.2, wc), ha="center", va="bottom",
                    fontsize=9, color="#08519c", fontweight="bold")

    ax.annotate(
        "bare masses: s/u = {:.2f} — almost no suppression!\n"
        "constituent: s/u = {:.2f} — the phenomenological value\n"
        "charm: {:.0e} — never produced from the vacuum".format(
            w_bare[2], w_con[2], w_con[3]),
        xy=(0.03, 0.06), xycoords="axes fraction", fontsize=11,
        bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="0.7", alpha=0.95))

    _style_ax(ax, "Quark flavor (bare / constituent mass)",
              "Production weight relative to u",
              "Schwinger flavor hierarchy: "
              r"$P \sim \exp(-\pi m_q^2/\kappa)$, "
              f"$\\kappa = {kappa:.3f}$ GeV$^2$")
    ax.legend(**_LEGEND_KW)
    fig.tight_layout()

    payload = {
        "kappa_gev2": kappa,
        "bare_masses_gev": BARE_MASSES,
        "constituent_masses_gev": dict(CONSTITUENT_MASSES),
        "weights_bare": {f: float(w) for f, w in zip(flavors, w_bare)},
        "weights_constituent": {f: float(w) for f, w in zip(flavors, w_con)},
    }
    save_study("flavor_hierarchy", fig, payload, args.output)
