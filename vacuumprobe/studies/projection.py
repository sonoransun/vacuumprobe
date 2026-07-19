"""
Study: how many events does an experiment need to establish P = 0.18?

Bootstrap-subsamples the short-range pair pool: for each pair count N,
resample N pairs, sample one cos(theta*) each (the experimental
observable) and fit. The empirical scatter of the fitted P is compared to
the analytic error law P_err = sqrt(3)/(|alpha1 alpha2| sqrt(N)) ~
3.06/sqrt(N), and the 3-sigma / 5-sigma discovery thresholds and STAR's
actual precision are marked, with a second axis converting pairs to
simulated pp events.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from ..observables import extract_polarization
from .runner import (
    ALPHA_PROD, STAR_P, get_pair_arrays, replay_correlations,
    sample_costheta_from_P, save_study, _style_ax, _LEGEND_KW, _FONT,
)

ERR_CONST = np.sqrt(3.0) / abs(ALPHA_PROD)  # ~3.06


def run(args) -> None:
    pa = get_pair_arrays(args.events, args.seed)
    rng = np.random.default_rng(args.seed + 3000)

    # Default-physics replay: the short-range pair pool
    P_pairs = replay_correlations(pa, rng)[pa.is_short]
    n_pool = len(P_pairs)
    pairs_per_event = n_pool / pa.n_events

    sizes = [s for s in (50, 100, 200, 500, 1000, 2000, 5000, 10000)
             if s <= n_pool]
    if not sizes:
        print(f"  projection: only {n_pool} short-range pairs in the pool "
              f"— need at least 50; increase --events.")
        return
    n_boot = 200
    emp_sigma, emp_mean = [], []
    for n in sizes:
        fits = np.empty(n_boot)
        for b in range(n_boot):
            sub = P_pairs[rng.integers(0, n_pool, size=n)]
            cts = sample_costheta_from_P(sub, rng)
            fits[b] = extract_polarization(cts)[0]
        emp_sigma.append(float(fits.std()))
        emp_mean.append(float(fits.mean()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    payload = {
        "n_events": pa.n_events, "seed": pa.seed,
        "pairs_per_event": pairs_per_event,
        "sizes": sizes, "empirical_sigma": emp_sigma,
        "empirical_mean": emp_mean, "n_bootstrap": n_boot,
    }

    # ── Panel 1: error scaling ──
    n_fine = np.logspace(np.log10(sizes[0]), np.log10(4e4), 100)
    ax1.loglog(n_fine, ERR_CONST / np.sqrt(n_fine), "k-", lw=1.5,
               label=rf"analytic ${ERR_CONST:.2f}/\sqrt{{N}}$")
    ax1.loglog(sizes, emp_sigma, "o", color="royalblue", markersize=8,
               label="bootstrap (200 resamples)")

    marks = {}
    for label, err, color in [
        (r"3$\sigma$ evidence", STAR_P / 3, "seagreen"),
        (r"5$\sigma$ discovery", STAR_P / 5, "crimson"),
        ("STAR stat. (0.035)", 0.035, "orange"),
    ]:
        n_req = (ERR_CONST / err) ** 2
        marks[label] = n_req
        ax1.axhline(err, color=color, ls=":", lw=1.1)
        ax1.axvline(n_req, color=color, ls=":", lw=1.1)
        ax1.annotate(f" {label}\n {n_req:,.0f} pairs"
                     f" ({n_req / pairs_per_event / 1e3:.0f}k events)",
                     (n_req, err), fontsize=8.5, color=color,
                     va="bottom", fontweight="bold")
    payload["required_pairs"] = {k: float(v) for k, v in marks.items()}

    _style_ax(ax1, r"Short-range $\Lambda\bar\Lambda$ pairs $N$",
              r"$\sigma(\hat{P})$",
              "Statistical reach of the correlation measurement")
    ax1.legend(**_LEGEND_KW, loc="lower left")

    # ── Panel 2: what a measurement at each N looks like ──
    true_p = float(np.mean(P_pairs))
    ax2.axhline(true_p, color="royalblue", ls="-", lw=1.4,
                label=f"true P (this config) = {true_p:.3f}")
    ax2.axhline(STAR_P, color="orange", ls=":", lw=1.4,
                label=f"STAR ({STAR_P})")
    ax2.axhline(0, color="0.55", ls="--", lw=0.8)
    ax2.errorbar(sizes, emp_mean, yerr=emp_sigma, fmt="o", color="royalblue",
                 markersize=7, capsize=4,
                 label="bootstrap mean ± scatter")
    ax2.set_xscale("log")
    _style_ax(ax2, r"Short-range pairs $N$", r"$\hat{P}$",
              "Measurement stability vs sample size")
    ax2.legend(**_LEGEND_KW)

    fig.suptitle(
        "Statistical projection: events needed to see the vacuum signal",
        fontsize=_FONT["suptitle"], fontweight="bold")
    fig.tight_layout()
    save_study("projection", fig, payload, args.output)
