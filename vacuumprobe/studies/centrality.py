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
from .runner import (
    STAR_ERR, STAR_P, run_system, save_study,
    _style_ax, _LEGEND_KW, _FONT,
)

# (n_coll_central, n_events): event counts scaled for roughly constant cost
SWEEP = [(20, 12000), (50, 10000), (100, 8000), (200, 5000),
         (400, 2500), (700, 1800), (955, 1500)]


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

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    payload = {
        "seed": seed,
        "systems": [name for name, _ in rows],
        "mean_multiplicity": mult, "signal_fraction": f_sig,
        "P_short": P, "P_short_err": P_err, "P_signal": P_sig,
        "short_pairs_per_event": pairs_ev,
    }

    # ── Panel 1: signal fraction collapse ──
    ax = axes[0]
    ax.loglog(mult[1:], f_sig[1:], "o-", color="#d62728", markersize=7,
              label="Au+Au (min-bias)")
    ax.loglog(mult[0], f_sig[0], "s", color="#1f77b4", markersize=10,
              label="p+p reference")
    guide = f_sig[0] * mult[0] / np.array(mult)
    ax.loglog(mult, guide, "k:", lw=1.2, label=r"$\propto 1/\langle N\rangle$")
    _style_ax(ax, r"Mean multiplicity $\langle N\rangle$",
              "Short-range signal fraction",
              "Combinatorial collapse of purity")
    ax.legend(**_LEGEND_KW)

    # ── Panel 2: inclusive P vs multiplicity ──
    ax = axes[1]
    ax.errorbar(mult[1:], P[1:], yerr=P_err[1:], fmt="o-", color="#d62728",
                markersize=7, capsize=4, label="Au+Au inclusive")
    ax.errorbar(mult[0], P[0], yerr=P_err[0], fmt="s", color="#1f77b4",
                markersize=10, capsize=4, label="p+p inclusive")
    ax.plot(mult, P_sig, "^--", color="0.4", markersize=6,
            label="same-origin (truth) — intact")
    ax.axhspan(STAR_P - STAR_ERR, STAR_P + STAR_ERR, color="orange",
               alpha=0.2, label="STAR band")
    ax.axhline(0, color="0.55", ls="--", lw=0.8)
    ax.set_xscale("log")
    _style_ax(ax, r"Mean multiplicity $\langle N\rangle$",
              r"$P_{\Lambda\bar{\Lambda}}$ (short-range)",
              "The signal itself survives; the measurement drowns")
    ax.legend(**{**_LEGEND_KW, "fontsize": 8.5})

    # ── Panel 3: pair combinatorics ──
    ax = axes[2]
    ax.loglog(mult, pairs_ev, "o-", color="seagreen", markersize=7,
              label="short-range pairs / event")
    guide2 = pairs_ev[0] * (np.array(mult) / mult[0]) ** 2
    ax.loglog(mult, guide2, "k:", lw=1.2,
              label=r"$\propto \langle N\rangle^2$")
    _style_ax(ax, r"Mean multiplicity $\langle N\rangle$",
              "Short-range pairs / event", "Combinatorial explosion")
    ax.legend(**_LEGEND_KW)

    fig.suptitle("Centrality scan: why STAR used p+p, not Au+Au",
                 fontsize=_FONT["suptitle"], fontweight="bold")
    fig.tight_layout()
    save_study("centrality", fig, payload, args.output)
