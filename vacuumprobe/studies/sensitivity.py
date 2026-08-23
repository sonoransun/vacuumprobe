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
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

from ..config import SpinParams
from ..plotstyle import COLORS, brand, ref_line, style_ax
from ..spin import expected_correlation_su6
from .runner import (
    STAR_ERR, STAR_P, get_pair_arrays, replay_correlations,
    save_study, truth_estimate,
)

# Single-hue sequential ramp built from s1 (compatible = light, excluded
# = deep blue); the house rule bans rainbow colormaps.
_S1_RAMP = mcolors.LinearSegmentedColormap.from_list(
    "s1_seq", [COLORS["surface"], COLORS["s1"], "#123a6b"])


def _star_band(ax, label=None):
    """STAR +/- 1 sigma band in the reserved star color."""
    ax.axhspan(STAR_P - STAR_ERR, STAR_P + STAR_ERR, color=COLORS["star"],
               alpha=0.10, lw=0)
    if label:
        ref_line(ax, STAR_P, label, color=COLORS["star"], va="top")


def _vref_line(ax, x, label=None):
    """Vertical counterpart of plotstyle.ref_line (local helper)."""
    ax.axvline(x, color=COLORS["muted"], linestyle=(0, (4, 4)),
               linewidth=1.2, zorder=2)
    if label:
        ax.annotate(label, xy=(x, 0.97), xycoords=("data", "axes fraction"),
                    ha="right", va="top", fontsize=8.5, rotation=90,
                    color=COLORS["muted"], xytext=(-3, 0),
                    textcoords="offset points")


def _label(ax, x, y, text, color, ha="left", va="center", size=9.5):
    ax.annotate(text, (x, y), ha=ha, va=va, fontsize=size, color=color)


_MC_KW = dict(color=COLORS["ink"], markersize=6,
              markeredgecolor=COLORS["surface"], markeredgewidth=1.0,
              linestyle="none")
_OPEN_KW = dict(color=COLORS["ink"], markersize=6, markerfacecolor="none",
                markeredgewidth=1.2, linestyle="none")
_FIT_KW = dict(color=COLORS["s1"], linestyle="--", linewidth=1.8)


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

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.2))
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
    _star_band(ax, f"STAR {STAR_P} ± {STAR_ERR:.3f}")
    ax.plot(f_fine, [expected_correlation_su6(f) * d_mean for f in f_fine],
            **_FIT_KW)
    ax.plot(f_grid, sig_mc, marker="o", **_MC_KW)
    ax.plot(f_grid, incl_mc, marker="o", **_OPEN_KW)
    _vref_line(ax, 0.25, "default 0.25")
    _label(ax, 0.50, 0.135,
           r"analytic  $\frac{1}{3}\,E[f_1 f_2]\,\langle D\rangle$",
           COLORS["s1"], size=11)
    _label(ax, 0.075, 0.265, "replay - signal", COLORS["ink2"])
    _label(ax, 0.10, 0.115, "replay -\ninclusive", COLORS["ink2"])
    style_ax(ax, "Feed-down fraction $f_{fd}$",
             r"$P_{\Lambda\bar{\Lambda}}$ (short-range)",
             "Feed-down dilution (quadratic)")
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
    _star_band(ax, "STAR")
    ax.plot(c_grid, base_incl * c_grid, **_FIT_KW)
    ax.plot(c_grid, c_mc, marker="o", **_MC_KW)
    _label(ax, 0.63, 0.076, "analytic (linear)", COLORS["s1"])
    _label(ax, 0.42, 0.032, "replay - inclusive", COLORS["ink2"])
    style_ax(ax, "Vacuum spin correlation fraction",
             r"$P_{\Lambda\bar{\Lambda}}$ (short-range)",
             "Correlated-pair fraction (linear)")
    payload["correlation_scan"] = {"grid": c_grid, "inclusive": c_mc}

    # ── Panel C: vs decoherence scale ──
    ax = axes[1, 0]
    s_grid = np.linspace(0.2, 3.0, 15)
    s_mc = [truth_estimate(replay_correlations(
        pa, rng, decoherence_scale=s)[short])[0] for s in s_grid]
    ax.axhspan(STAR_P - STAR_ERR, STAR_P + STAR_ERR, color=COLORS["star"],
               alpha=0.10, lw=0)
    ref_line(ax, STAR_P, "STAR", color=COLORS["star"], va="top", x=0.14)
    ax.plot(s_grid, [_analytic_inclusive(pa, 0.25, s) for s in s_grid],
            **_FIT_KW)
    ax.plot(s_grid, s_mc, marker="o", **_MC_KW)
    _vref_line(ax, 0.8, "default 0.8")
    _label(ax, 1.55, 0.152, "analytic", COLORS["s1"], va="bottom")
    _label(ax, 1.55, 0.143, "replay - inclusive", COLORS["ink2"], va="top")
    style_ax(ax, r"Decoherence scale $\sigma$ (in $\Delta R$)",
             r"$P_{\Lambda\bar{\Lambda}}$ (short-range)",
             "Decoherence saturates once $\\sigma \\gg$ pair separation")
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
                       cmap=_S1_RAMP, shading="auto")
    cs1 = ax.contour(f_axis, s_axis, chi2, levels=[1.0],
                     colors=[COLORS["accent"]], linewidths=[1.8])
    cs2 = ax.contour(f_axis, s_axis, chi2, levels=[4.0],
                     colors=[COLORS["muted"]], linewidths=[1.2],
                     linestyles="dashed")
    ax.clabel(cs1, fmt={1.0: r"1$\sigma$"}, fontsize=8.5)
    ax.clabel(cs2, fmt={4.0: r"2$\sigma$"}, fontsize=8.5)
    # accent, not star: this is the default-config point, not a STAR datum
    ax.plot(0.25, 0.8, "D", color=COLORS["accent"], markersize=8,
            markeredgecolor=COLORS["surface"], markeredgewidth=1.0, zorder=5)
    ax.annotate("simulation default", (0.25, 0.8), xytext=(10, 8),
                textcoords="offset points", fontsize=9.5,
                color=COLORS["ink2"])
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(r"$\chi^2$ vs STAR (capped at 25)", color=COLORS["ink2"],
                 fontsize=10.5)
    cb.outline.set_edgecolor(COLORS["axis"])
    cb.outline.set_linewidth(0.8)
    cb.ax.tick_params(color=COLORS["axis"], labelcolor=COLORS["muted"],
                      labelsize=9)
    style_ax(ax, "Feed-down fraction $f_{fd}$",
             r"Decoherence scale $\sigma$",
             "STAR-compatible parameter region", grid=False)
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

    fig.suptitle("Parameter sensitivity of the vacuum spin signal")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    brand(fig, note=f"pp sqrt(s)=200 GeV - {pa.n_events:,} events - "
                    f"seed {pa.seed} - replay engine")
    save_study("sensitivity", fig, payload, args.output)
