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
from ..plotstyle import COLORS, brand, ref_line, style_ax, zero_line
from .runner import (
    ALPHA_PROD, STAR_P, get_pair_arrays, replay_correlations,
    sample_costheta_from_P, save_study,
)

ERR_CONST = np.sqrt(3.0) / abs(ALPHA_PROD)  # ~3.06


def _label(ax, x, y, text, color, ha="left", va="center", size=9.5):
    ax.annotate(text, (x, y), ha=ha, va=va, fontsize=size, color=color)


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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))
    payload = {
        "n_events": pa.n_events, "seed": pa.seed,
        "pairs_per_event": pairs_per_event,
        "sizes": sizes, "empirical_sigma": emp_sigma,
        "empirical_mean": emp_mean, "n_bootstrap": n_boot,
    }

    # ── Panel 1: error scaling ──
    n_fine = np.logspace(np.log10(sizes[0]), np.log10(4e4), 100)
    ax1.loglog(n_fine, ERR_CONST / np.sqrt(n_fine), color=COLORS["s1"],
               linestyle="--", linewidth=1.8)
    ax1.loglog(sizes, emp_sigma, "o", color=COLORS["ink"], markersize=6.5,
               markeredgecolor=COLORS["surface"], markeredgewidth=1.0)
    _label(ax1, 320, 0.21, r"analytic  $%.2f/\sqrt{N}$" % ERR_CONST,
           COLORS["s1"], size=11)
    _label(ax1, 90, 0.50, "bootstrap (200 resamples)", COLORS["ink2"])

    marks = {}
    for label, err, color, va, x in [
        (r"3$\sigma$ evidence", STAR_P / 3, COLORS["muted"], "bottom", 0.985),
        (r"5$\sigma$ discovery", STAR_P / 5, COLORS["muted"], "bottom", 0.55),
        ("STAR stat. (0.035)", 0.035, COLORS["star"], "top", 0.55),
    ]:
        n_req = (ERR_CONST / err) ** 2
        marks[label] = n_req
        ref_line(ax1, err,
                 f"{label} - {n_req:,.0f} pairs "
                 f"({n_req / pairs_per_event / 1e3:.0f}k events)",
                 color=color, va=va, x=x)
    payload["required_pairs"] = {k: float(v) for k, v in marks.items()}

    style_ax(ax1, r"Short-range $\Lambda\bar\Lambda$ pairs $N$",
             r"$\sigma(\hat{P})$",
             "Statistical reach of the correlation measurement")

    # ── Panel 2: what a measurement at each N looks like ──
    true_p = float(np.mean(P_pairs))
    zero_line(ax2)
    ref_line(ax2, true_p, f"model truth {true_p:.3f}", color=COLORS["s1"],
             va="top")
    ref_line(ax2, STAR_P, f"STAR ({STAR_P})", color=COLORS["star"],
             va="bottom")
    ax2.errorbar(sizes, emp_mean, yerr=emp_sigma, fmt="o",
                 color=COLORS["ink"], markersize=6.5, capsize=2.5,
                 markeredgecolor=COLORS["surface"], markeredgewidth=1.0)
    ax2.set_xscale("log")
    # air on the right so the ref-line labels clear the last error bar,
    # and headroom on top for the series label
    ax2.set_xlim(right=sizes[-1] * 4.5)
    lo, hi = ax2.get_ylim()
    ax2.set_ylim(lo, hi + 0.14 * (hi - lo))
    _label(ax2, sizes[0] * 1.1, hi + 0.05 * (hi - lo),
           "bootstrap mean ± scatter", COLORS["ink2"])
    style_ax(ax2, r"Short-range pairs $N$", r"$\hat{P}$",
             "Measurement stability vs sample size")

    fig.suptitle(
        "Statistical projection: events needed to see the vacuum signal")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    brand(fig, note=f"pp sqrt(s)=200 GeV - {pa.n_events:,} events - "
                    f"seed {pa.seed} - replay engine")
    save_study("projection", fig, payload, args.output)
