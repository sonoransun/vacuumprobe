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
import matplotlib.ticker as mticker

from ..config import CollisionType, SimulationConfig
from ..plotstyle import COLORS, brand, style_ax, zero_line
from .runner import STAR_ERR, STAR_P, run_system, save_study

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

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), sharex=True)
    payload = {
        "seed": args.seed, "n_events_per_point": n_ev, "sqrt_s": SQRT_S,
        "candidates_per_event": cand, "short_pairs_per_event": pairs,
        "signal_fraction": f_sig, "P_short": P, "P_short_err": P_err,
        "note": ("energy enters only via string count and pair rapidity "
                 "width (both ~ln sqrt_s); intrinsic spin physics is "
                 "energy-independent in this model"),
    }

    # Display-only statistical bands (Poisson counts, binomial fraction)
    n_short = np.array([r.n_pairs_short["LLbar"] for r in rows], dtype=float)
    cand_err = np.sqrt(cand * n_ev) / n_ev
    pairs_err = np.sqrt(np.maximum(n_short, 1.0)) / n_ev
    f_sig_err = np.sqrt(np.clip(f_sig * (1 - f_sig), 0, None)
                        / np.maximum(n_short, 1.0))

    s1 = COLORS["s1"]
    point_kw = dict(fmt="o-", color=s1, markersize=6.5, lw=2, capsize=2.5,
                    markeredgecolor=COLORS["surface"], markeredgewidth=1,
                    zorder=3)

    def _panel(ax, y, yerr, ylabel, title):
        ax.fill_between(SQRT_S, y - yerr, y + yerr, color=s1, alpha=0.12,
                        lw=0, zorder=2)
        ax.errorbar(SQRT_S, y, yerr=yerr, **point_kw)
        style_ax(ax, None, ylabel, title)
        ax.set_xscale("log")
        ax.set_xlim(48, 1150)
        ax.set_xticks(SQRT_S)
        ax.set_xticklabels([f"{s:g}" for s in SQRT_S])
        ax.xaxis.set_minor_locator(plt.NullLocator())

    _panel(axes[0, 0], cand, cand_err,
           r"$\Lambda$ candidates / event ($|y| < 1$)",
           "Yields grow with multiplicity")

    _panel(axes[0, 1], pairs, pairs_err,
           r"short-range $\Lambda\bar{\Lambda}$ pairs / event",
           "Short-range pairs track the yield")

    _panel(axes[1, 0], f_sig, f_sig_err,
           "short-range signal fraction",
           "Purity falls slowly as multiplicity rises")
    axes[1, 0].set_ylim(0, 1)

    ax = axes[1, 1]
    _panel(ax, P, P_err, r"$P_{\Lambda\bar{\Lambda}}$ (short-range)",
           "The signal is stable in energy")
    zero_line(ax)
    ax.errorbar([200.0 * 1.06], [STAR_P], yerr=[STAR_ERR], fmt="D",
                color=COLORS["star"], markersize=7, capsize=2.5,
                markeredgecolor=COLORS["surface"], markeredgewidth=1,
                zorder=4)
    ax.annotate("STAR (200 GeV)", xy=(200.0 * 1.06, STAR_P + STAR_ERR),
                xytext=(0, 7), textcoords="offset points", ha="center",
                fontsize=9.5, color=COLORS["star"])
    ax.annotate("simulation", xy=(510.0, float(P[2] - P_err[2])),
                xytext=(0, -9), textcoords="offset points", ha="center",
                va="top", fontsize=9.5, color=s1)
    ax.set_ylim(min(-0.02, float((P - P_err).min()) - 0.02),
                max(0.26, STAR_P + STAR_ERR + 0.06))

    for a in axes[1]:
        a.set_xlabel(r"$\sqrt{s}$ (GeV)")

    fig.suptitle("Energy scan: pp collisions from 62.4 to 900 GeV")
    fig.tight_layout(rect=(0, 0.035, 1, 0.965))
    brand(fig, note=f"pp {SQRT_S[0]:g}-{SQRT_S[-1]:g} GeV - "
                    f"{n_ev // 1000}k events/point - seed {args.seed}")
    save_study("energy_scan", fig, payload, args.output)
