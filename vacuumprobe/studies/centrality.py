"""
Study: where does event multiplicity kill the vacuum signal?

Regenerates heavy-ion systems across n_coll_central (centrality proxy)
and tracks the signal fraction, the inclusive short-range P and the pair
combinatorics against mean multiplicity, with the pp point as reference.
Quantifies why STAR measured the correlation in p+p rather than Au+Au:
the same-origin signal is intact per pair, but combinatorial pairs
(growing ~ multiplicity^2) dilute it toward zero.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from ..config import CollisionType, HeavyIonParams, SimulationConfig
from .runner import STAR_ERR, STAR_P, run_system, save_study
from ..plotstyle import (
    COLORS, SYSTEM_COLORS, SYSTEM_LABELS, SYSTEM_MARKERS,
    brand, style_ax, zero_line,
)

# (n_coll_central, n_events): event counts scaled for roughly constant cost
SWEEP = [(20, 12000), (50, 10000), (100, 8000), (200, 5000),
         (400, 2500), (700, 1800), (955, 1500)]

_C_AU = SYSTEM_COLORS["heavy_ion"]
_C_PP = SYSTEM_COLORS["pp"]
_M_AU = SYSTEM_MARKERS["heavy_ion"]
_M_PP = SYSTEM_MARKERS["pp"]
_GUIDE_KW = dict(color=COLORS["muted"], linestyle=(0, (4, 4)),
                 linewidth=1.2, zorder=2)
_PT_KW = dict(markeredgecolor=COLORS["surface"], markeredgewidth=1)


def _pp_tag(ax, x, y, dx=6, dy=6):
    """Small p+p identity tag next to the reference point."""
    ax.annotate(SYSTEM_LABELS["pp"], (x, y), xytext=(dx, dy),
                textcoords="offset points", ha="left", va="bottom",
                fontsize=10, color=_C_PP, fontweight="semibold")


def run(args) -> None:
    seed = args.seed
    rows = []

    # pp reference point
    pp_cfg = SimulationConfig(collision_type=CollisionType.PP, sqrt_s=200.0,
                              n_events=20000, random_seed=seed)
    print("    pp reference ...")
    res = run_system(pp_cfg)
    rows.append(("pp", res))

    for n_coll, n_ev in SWEEP:
        print(f"    Au+Au n_coll_central={n_coll} ({n_ev} events) ...")
        cfg = SimulationConfig(
            collision_type=CollisionType.HEAVY_ION, sqrt_s=200.0,
            n_events=n_ev, random_seed=seed + n_coll,
            heavy_ion=HeavyIonParams(n_coll_central=n_coll,
                                     global_polarization=0.01),
        )
        rows.append((f"AuAu-{n_coll}", run_system(cfg)))

    mult = np.array([r.multiplicity.mean() for _, r in rows])
    f_sig = np.array([r.signal_fraction_short.get("LLbar", 0.0)
                      for _, r in rows])
    P = np.array([r.P_short["LLbar"][0] for _, r in rows])
    P_err = np.array([r.P_short["LLbar"][1] for _, r in rows])
    P_sig = np.array([r.P_signal_short.get("LLbar", (0, 1))[0]
                      for _, r in rows])
    pairs_ev = np.array([r.n_pairs_short["LLbar"] / r.n_events
                         for _, r in rows])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
    payload = {
        "seed": seed,
        "systems": [name for name, _ in rows],
        "mean_multiplicity": mult, "signal_fraction": f_sig,
        "P_short": P, "P_short_err": P_err, "P_signal": P_sig,
        "short_pairs_per_event": pairs_ev,
    }

    # ── Panel 1: signal fraction collapse ──
    ax = axes[0]
    ax.loglog(mult[1:], f_sig[1:], marker=_M_AU, linestyle="-",
              color=_C_AU, markersize=6.5, linewidth=1.8, **_PT_KW)
    ax.loglog(mult[0], f_sig[0], marker=_M_PP, linestyle="none",
              color=_C_PP, markersize=8, zorder=5, **_PT_KW)
    _pp_tag(ax, mult[0], f_sig[0])
    guide = f_sig[0] * mult[0] / np.array(mult)
    ax.loglog(mult, guide, **_GUIDE_KW)
    ax.annotate(r"$\propto 1/\langle N\rangle$",
                (mult[-2], guide[-2]), xytext=(4, 4),
                textcoords="offset points", ha="left", va="bottom",
                fontsize=9.5, color=COLORS["muted"])
    ax.annotate("Au+Au (min-bias)", (mult[4], f_sig[4]), xytext=(8, 6),
                textcoords="offset points", ha="left", va="bottom",
                fontsize=9.5, color=_C_AU)
    style_ax(ax, r"Mean multiplicity $\langle N\rangle$",
             "Short-range signal fraction",
             "Combinatorial collapse of purity")

    # ── Panel 2: inclusive P vs multiplicity ──
    ax = axes[1]
    zero_line(ax)
    ax.axhspan(STAR_P - STAR_ERR, STAR_P + STAR_ERR,
               color=COLORS["star"], alpha=0.10, linewidth=0, zorder=1)
    ax.axhline(STAR_P, color=COLORS["star"], linestyle=(0, (4, 4)),
               linewidth=1.2, zorder=2)
    ax.annotate("STAR p+p", xy=(0.985, STAR_P - STAR_ERR),
                xycoords=("axes fraction", "data"), xytext=(0, -3),
                textcoords="offset points", ha="right", va="top",
                fontsize=8.5, color=COLORS["star"])
    # Truth markers share x with the inclusive error bars: stagger by 4%
    ax.plot(mult * 1.04, P_sig, marker=_M_AU, linestyle=(0, (4, 3)),
            color=_C_AU, markersize=6, linewidth=1.4,
            markerfacecolor="none", markeredgecolor=_C_AU,
            markeredgewidth=1.2, zorder=3)
    ax.errorbar(mult[1:], P[1:], yerr=P_err[1:], fmt=_M_AU + "-",
                color=_C_AU, markersize=6.5, linewidth=1.8, zorder=4,
                **_PT_KW)
    ax.errorbar(mult[0], P[0], yerr=P_err[0], fmt=_M_PP, color=_C_PP,
                markersize=8, zorder=5, **_PT_KW)
    _pp_tag(ax, mult[0], P[0], dx=8, dy=-2)
    ax.annotate("same-origin (truth): intact", (mult[-3] * 1.04, P_sig[-3]),
                xytext=(0, 10), textcoords="offset points",
                ha="center", va="bottom", fontsize=9.5, color=_C_AU)
    ax.annotate("inclusive: diluted", (90.0, 0.018),
                ha="center", va="bottom", fontsize=9.5, color=_C_AU)
    ax.set_xscale("log")
    style_ax(ax, r"Mean multiplicity $\langle N\rangle$",
             r"$P_{\Lambda\bar{\Lambda}}$ (short-range)",
             "The signal survives; the measurement drowns")

    # ── Panel 3: pair combinatorics ──
    ax = axes[2]
    ax.loglog(mult[1:], pairs_ev[1:], marker=_M_AU, linestyle="-",
              color=_C_AU, markersize=6.5, linewidth=1.8, **_PT_KW)
    ax.loglog(mult[0], pairs_ev[0], marker=_M_PP, linestyle="none",
              color=_C_PP, markersize=8, zorder=5, **_PT_KW)
    _pp_tag(ax, mult[0], pairs_ev[0], dx=6, dy=-14)
    guide2 = pairs_ev[0] * (np.array(mult) / mult[0]) ** 2
    ax.loglog(mult, guide2, **_GUIDE_KW)
    ax.annotate(r"$\propto \langle N\rangle^2$",
                (mult[-3], guide2[-3]), xytext=(-8, 4),
                textcoords="offset points", ha="right", va="bottom",
                fontsize=9.5, color=COLORS["muted"])
    ax.annotate("Au+Au (min-bias)", (mult[4], pairs_ev[4]), xytext=(8, -8),
                textcoords="offset points", ha="left", va="top",
                fontsize=9.5, color=_C_AU)
    style_ax(ax, r"Mean multiplicity $\langle N\rangle$",
             "Short-range pairs / event", "Combinatorial explosion")

    fig.suptitle("Centrality scan: why STAR used p+p, not Au+Au")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    brand(fig, note=f"pp 20,000 events + Au+Au n_coll sweep "
                    f"{SWEEP[0][0]}-{SWEEP[-1][0]} - sqrt(s)=200 GeV"
                    f" - seed {seed}")
    save_study("centrality", fig, payload, args.output)
