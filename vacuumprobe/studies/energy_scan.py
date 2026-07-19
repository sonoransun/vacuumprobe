"""
Study: energy dependence of yields and the vacuum signal in pp.

Regenerates pp systems across sqrt(s) in {62.4, 200, 510, 900} GeV and
tracks Lambda yields, short-range pair yields, signal fraction and the
inclusive P. Energy enters the model through the string count
(~ln sqrt_s) and the pair rapidity width (~ln sqrt_s); the intrinsic
spin physics is energy-independent — trends here are multiplicity- and
acceptance-driven, which the payload states explicitly.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from ..config import CollisionType, SimulationConfig
from .runner import (
    STAR_ERR, STAR_P, run_system, save_study,
    _style_ax, _LEGEND_KW, _FONT,
)

SQRT_S = [62.4, 200.0, 510.0, 900.0]


def run(args) -> None:
    n_ev = 20000
    rows = []
    for i, s in enumerate(SQRT_S):
        print(f"    pp at sqrt(s) = {s} GeV ({n_ev} events) ...")
        cfg = SimulationConfig(collision_type=CollisionType.PP, sqrt_s=s,
                               n_events=n_ev, random_seed=args.seed + i)
        rows.append(run_system(cfg))

    cand = np.array([len(r.lambda_pt) / r.n_events for r in rows])
    pairs = np.array([r.n_pairs_short["LLbar"] / r.n_events for r in rows])
    f_sig = np.array([r.signal_fraction_short.get("LLbar", 0.0)
                      for r in rows])
    P = np.array([r.P_short["LLbar"][0] for r in rows])
    P_err = np.array([r.P_short["LLbar"][1] for r in rows])

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    payload = {
        "seed": args.seed, "n_events_per_point": n_ev, "sqrt_s": SQRT_S,
        "candidates_per_event": cand, "short_pairs_per_event": pairs,
        "signal_fraction": f_sig, "P_short": P, "P_short_err": P_err,
        "note": ("energy enters only via string count and pair rapidity "
                 "width (both ~ln sqrt_s); intrinsic spin physics is "
                 "energy-independent in this model"),
    }

    ax = axes[0]
    ax.semilogx(SQRT_S, cand, "o-", color="#1f77b4", markersize=8,
                label=r"$\Lambda$ candidates / event ($|y|<1$)")
    ax.semilogx(SQRT_S, pairs, "s-", color="seagreen", markersize=8,
                label="short-range pairs / event")
    _style_ax(ax, r"$\sqrt{s}$ (GeV)", "Yield per event",
              "Yields grow with multiplicity")
    ax.legend(**_LEGEND_KW)

    ax = axes[1]
    ax.semilogx(SQRT_S, f_sig, "o-", color="#d62728", markersize=8)
    _style_ax(ax, r"$\sqrt{s}$ (GeV)", "Short-range signal fraction",
              "Purity falls slowly as multiplicity rises")
    ax.set_ylim(0, 1)

    ax = axes[2]
    ax.errorbar(SQRT_S, P, yerr=P_err, fmt="o-", color="royalblue",
                markersize=8, capsize=4, label="simulation")
    ax.axhspan(STAR_P - STAR_ERR, STAR_P + STAR_ERR, color="orange",
               alpha=0.2, label="STAR band (200 GeV)")
    ax.axhline(0, color="0.55", ls="--", lw=0.8)
    ax.set_xscale("log")
    _style_ax(ax, r"$\sqrt{s}$ (GeV)",
              r"$P_{\Lambda\bar{\Lambda}}$ (short-range)",
              "Signal is stable in energy (multiplicity-driven drift)")
    ax.legend(**_LEGEND_KW)

    fig.suptitle("Energy scan: pp collisions from 62.4 to 900 GeV",
                 fontsize=_FONT["suptitle"], fontweight="bold")
    fig.tight_layout()
    save_study("energy_scan", fig, payload, args.output)
