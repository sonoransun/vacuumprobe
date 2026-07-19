"""
Study: which physics dominates the measured signal?

1D scans of the short-range correlation against feeddown_fraction,
vacuum_spin_correlation and decoherence_scale (replay engine — each point
costs milliseconds), plus a 2D chi^2 map over (feed-down x decoherence)
against the STAR point: the poor-man's parameter inference. Monte Carlo
scan points are overlaid on the exact analytic expectation

    P_signal = (1/3) ((1-f) + f/3)^2 <D>_short
    P_inclusive = P_signal * f_sig(short)

which doubles as a validation of expected_correlation_su6.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from ..config import SpinParams
from ..spin import expected_correlation_su6
from .runner import (
    STAR_ERR, STAR_P, get_pair_arrays, replay_correlations,
    save_study, truth_estimate, _style_ax, _LEGEND_KW, _FONT,
)


def _mean_decoh_same_short(pa, sigma):
    m = pa.same_origin & pa.is_short
    return float(np.exp(-pa.delta_r[m] ** 2 / (2 * sigma ** 2)).mean())


def _analytic_inclusive(pa, f_fd, sigma,
                        depol=SpinParams().sigma0_depolarization):
    """Exact expectation of the inclusive short-range truth P."""
    short = pa.is_short
    same_short = pa.same_origin & short
    f_eff2 = ((1 - f_fd) + f_fd * depol) ** 2
    d_sum = float(np.exp(-pa.delta_r[same_short] ** 2
                         / (2 * sigma ** 2)).sum())
    return (1.0 / 3.0) * f_eff2 * d_sum / max(int(short.sum()), 1)


def run(args) -> None:
    pa = get_pair_arrays(args.events, args.seed)
    rng = np.random.default_rng(args.seed + 2000)
    short = pa.is_short
    same_short = pa.same_origin & short
    f_sig = same_short.sum() / max(short.sum(), 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5))
    payload: dict = {"n_events": pa.n_events, "seed": pa.seed,
                     "f_sig_short": float(f_sig)}

    # ── Panel A: vs feed-down fraction ──
    ax = axes[0, 0]
    f_grid = np.linspace(0, 1, 11)
    sig_mc, incl_mc = [], []
    for f in f_grid:
        P = replay_correlations(pa, rng, feeddown_fraction=f)
        sig_mc.append(truth_estimate(P[same_short])[0])
        incl_mc.append(truth_estimate(P[short])[0])
    d_mean = _mean_decoh_same_short(pa, 0.8)
    f_fine = np.linspace(0, 1, 200)
    ax.plot(f_fine, [expected_correlation_su6(f) * d_mean for f in f_fine],
            "k-", lw=1.5, label=r"analytic $\frac{1}{3}E[f_1f_2]\langle D\rangle$")
    ax.plot(f_grid, sig_mc, "o", color="royalblue", label="replay (signal)")
    ax.plot(f_grid, incl_mc, "s", color="seagreen",
            label="replay (inclusive)")
    ax.axhspan(STAR_P - STAR_ERR, STAR_P + STAR_ERR, color="orange", alpha=0.2)
    ax.axvline(0.25, color="0.4", ls=":", lw=1, label="default 0.25")
    _style_ax(ax, "Feed-down fraction $f_{fd}$",
              r"$P_{\Lambda\bar{\Lambda}}$ (short-range)",
              "Feed-down dilution (quadratic)")
    ax.legend(**_LEGEND_KW)
    payload["feeddown_scan"] = {"grid": f_grid, "signal": sig_mc,
                                "inclusive": incl_mc}

    # ── Panel B: vs vacuum spin correlation ──
    ax = axes[0, 1]
    c_grid = np.linspace(0, 1, 11)
    c_mc = []
    for c in c_grid:
        P = replay_correlations(pa, rng, vacuum_spin_correlation=c)
        c_mc.append(truth_estimate(P[short])[0])
    base_incl = _analytic_inclusive(pa, 0.25, 0.8)
    ax.plot(c_grid, base_incl * c_grid, "k-", lw=1.5,
            label="analytic (linear)")
    ax.plot(c_grid, c_mc, "o", color="royalblue", label="replay (inclusive)")
    ax.axhspan(STAR_P - STAR_ERR, STAR_P + STAR_ERR, color="orange", alpha=0.2,
               label="STAR band")
    _style_ax(ax, "Vacuum spin correlation fraction",
              r"$P_{\Lambda\bar{\Lambda}}$ (short-range)",
              "Correlated-pair fraction (linear)")
    ax.legend(**_LEGEND_KW)
    payload["correlation_scan"] = {"grid": c_grid, "inclusive": c_mc}

    # ── Panel C: vs decoherence scale ──
    ax = axes[1, 0]
    s_grid = np.linspace(0.2, 3.0, 15)
    s_mc = [truth_estimate(replay_correlations(
        pa, rng, decoherence_scale=s)[short])[0] for s in s_grid]
    ax.plot(s_grid, [_analytic_inclusive(pa, 0.25, s) for s in s_grid],
            "k-", lw=1.5, label="analytic")
    ax.plot(s_grid, s_mc, "o", color="royalblue", label="replay (inclusive)")
    ax.axhspan(STAR_P - STAR_ERR, STAR_P + STAR_ERR, color="orange", alpha=0.2)
    ax.axvline(0.8, color="0.4", ls=":", lw=1, label="default 0.8")
    _style_ax(ax, r"Decoherence scale $\sigma$ (in $\Delta R$)",
              r"$P_{\Lambda\bar{\Lambda}}$ (short-range)",
              "Decoherence saturates once $\\sigma \\gg$ pair separation")
    ax.legend(**_LEGEND_KW)
    payload["decoherence_scan"] = {"grid": s_grid, "inclusive": s_mc}

    # ── Panel D: chi^2 map (feed-down x decoherence) vs STAR ──
    ax = axes[1, 1]
    f_axis = np.linspace(0.0, 0.7, 57)
    s_axis = np.linspace(0.2, 2.5, 47)
    chi2 = np.empty((len(s_axis), len(f_axis)))
    for i, s in enumerate(s_axis):
        for j, f in enumerate(f_axis):
            p = _analytic_inclusive(pa, f, s)
            chi2[i, j] = ((p - STAR_P) / STAR_ERR) ** 2
    im = ax.pcolormesh(f_axis, s_axis, np.minimum(chi2, 25),
                       cmap="viridis_r", shading="auto")
    cs = ax.contour(f_axis, s_axis, chi2, levels=[1.0, 4.0],
                    colors=["white", "0.85"], linewidths=[2, 1.2])
    ax.clabel(cs, fmt={1.0: r"1$\sigma$", 4.0: r"2$\sigma$"}, fontsize=9)
    ax.plot(0.25, 0.8, "r*", markersize=16, markeredgecolor="k",
            label="simulation default")
    plt.colorbar(im, ax=ax, label=r"$\chi^2$ vs STAR (capped at 25)")
    _style_ax(ax, "Feed-down fraction $f_{fd}$",
              r"Decoherence scale $\sigma$",
              "STAR-compatible parameter region")
    ax.legend(**_LEGEND_KW, loc="upper right")
    ij = np.unravel_index(np.argmin(chi2), chi2.shape)
    payload["chi2_map"] = {
        "f_axis": f_axis, "s_axis": s_axis,
        "best_fit": {"feeddown": float(f_axis[ij[1]]),
                     "sigma": float(s_axis[ij[0]]),
                     "chi2": float(chi2[ij])},
        "note": ("chi2 of the analytic inclusive short-range P against "
                 "STAR 0.181 +/- 0.041; assumes the simulated kinematics "
                 "(f_sig, Delta_R distribution) are correct"),
    }

    fig.suptitle("Parameter sensitivity of the vacuum spin signal",
                 fontsize=_FONT["suptitle"], fontweight="bold")
    fig.tight_layout()
    save_study("sensitivity", fig, payload, args.output)
