"""
Study: closure test of the decoherence-scale extraction.

Injects a known sigma_true via replay, builds the inclusive P(Delta_R)
through the experimental fit path, fits the Gaussian model
P0 exp(-DR^2/2 sigma^2) exactly as plot_correlation_vs_separation does,
and compares sigma_fit against sigma_true. The second panel exposes the
bias mechanism: the inclusive P(Delta_R) is the intrinsic Gaussian times
the Delta_R-dependent signal fraction, so fitting a pure Gaussian to it
inherits the shape of f_sig(Delta_R).
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

from ..observables import extract_polarization
from ..plotstyle import COLORS, LEGEND_KW, SERIES, brand, style_ax, zero_line
from .runner import (
    get_pair_arrays, replay_correlations, sample_costheta_from_P,
    save_study,
)

SIGMA_TRUE = [0.4, 0.8, 1.2, 1.6, 2.4]


def _gauss(x, p0, s):
    return p0 * np.exp(-x**2 / (2 * s**2))


def run(args) -> None:
    pa = get_pair_arrays(args.events, args.seed)
    rng = np.random.default_rng(args.seed + 5000)

    dr_edges = np.linspace(0, 3.0, 11)
    dr_c = 0.5 * (dr_edges[:-1] + dr_edges[1:])
    bin_masks = [(pa.delta_r >= dr_edges[k]) & (pa.delta_r < dr_edges[k + 1])
                 for k in range(len(dr_edges) - 1)]

    fits, curves = [], {}
    for s_true in SIGMA_TRUE:
        P = replay_correlations(pa, rng, decoherence_scale=s_true)
        p_vals, p_errs = [], []
        for m in bin_masks:
            if m.sum() > 10:
                cts = sample_costheta_from_P(P[m], rng, oversample=25)
                p, e = extract_polarization(cts)
            else:
                p, e = 0.0, 1.0
            p_vals.append(p)
            p_errs.append(max(e, 1e-4))
        p_vals, p_errs = np.array(p_vals), np.array(p_errs)
        try:
            popt, pcov = curve_fit(_gauss, dr_c, p_vals, p0=[0.2, 1.0],
                                   sigma=p_errs, absolute_sigma=True,
                                   maxfev=5000)
            s_fit, s_fit_err = abs(popt[1]), float(np.sqrt(pcov[1, 1]))
        except (RuntimeError, ValueError):
            s_fit, s_fit_err = None, None
        fits.append((s_true, s_fit, s_fit_err))
        curves[s_true] = (p_vals, p_errs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4))
    payload = {
        "n_events": pa.n_events, "seed": pa.seed,
        "dr_centers": dr_c,
        "results": [{"sigma_true": t, "sigma_fit": f, "sigma_fit_err": e}
                    for t, f, e in fits],
    }

    # ── Panel 1: closure ──
    ok = [f for f in fits if f[1] is not None]
    t = np.array([f[0] for f in ok])
    fvals = np.array([f[1] for f in ok])
    ferrs = np.array([f[2] for f in ok])
    ax1.plot([0, 3], [0, 3], linestyle=(0, (4, 4)), lw=1.4,
             color=COLORS["muted"], zorder=2)
    ax1.annotate("perfect recovery", xy=(2.62, 2.72), ha="right",
                 va="bottom", fontsize=9, color=COLORS["muted"],
                 rotation=38, rotation_mode="anchor")
    if len(ok):
        ax1.errorbar(t, fvals, yerr=ferrs, fmt="o", color=COLORS["s1"],
                     markersize=7, capsize=2.5, markeredgecolor=COLORS["surface"],
                     markeredgewidth=1, zorder=3)
        ax1.annotate("Gaussian fit to\ninclusive $P(\\Delta R)$",
                     xy=(t[-1], fvals[-1] - ferrs[-1]),
                     xytext=(0, -10), textcoords="offset points",
                     ha="center", va="top", fontsize=9.5,
                     color=COLORS["s1"])
    ax1.annotate("recovery saturates —\nthe pure-Gaussian fit inherits the\n"
                 "falling $f_{\\rm sig}(\\Delta R)$ shape",
                 xy=(0.13, 2.88), ha="left", va="top", fontsize=9.5,
                 color=COLORS["ink2"], linespacing=1.45)
    style_ax(ax1, r"$\sigma_{\rm true}$ (injected)",
             r"$\sigma_{\rm fit}$ (recovered)",
             "Recovered vs injected scale")
    ax1.set_xlim(0, 3)
    ax1.set_ylim(0, 3)

    # ── Panel 2: the bias mechanism ──
    bin_w = dr_edges[1] - dr_edges[0]
    for j, (s_true, _, _) in enumerate(fits):
        p_vals, p_errs = curves[s_true]
        xoff = (j - (len(fits) - 1) / 2) * 0.04 * bin_w
        ax2.errorbar(dr_c + xoff, p_vals, yerr=p_errs, fmt="o-",
                     color=SERIES[j], markersize=4.5, lw=1.5, capsize=2.5,
                     markeredgecolor=COLORS["surface"], markeredgewidth=0.8,
                     label=rf"$\sigma_{{\rm true}} = {s_true}$", zorder=3)
    # signal fraction shape on a twin axis, far behind the curves
    f_sig_dr = np.array([
        (pa.same_origin & m).sum() / max(m.sum(), 1) for m in bin_masks
    ])
    ax2b = ax2.twinx()
    ax2b.fill_between(dr_c, f_sig_dr, color=COLORS["muted"], alpha=0.15,
                      step="mid", lw=0)
    ax2b.set_ylabel(r"signal fraction $f_{\rm sig}(\Delta R)$ (shaded)",
                    fontsize=9.5, color=COLORS["muted"])
    ax2b.set_ylim(0, 1.05)
    ax2b.spines["right"].set_visible(True)
    ax2b.spines["right"].set_color(COLORS["axis"])
    ax2b.spines["top"].set_visible(False)
    ax2b.tick_params(labelsize=8.5, colors=COLORS["axis"],
                     labelcolor=COLORS["muted"])
    ax2.set_zorder(ax2b.get_zorder() + 1)
    ax2.patch.set_visible(False)
    zero_line(ax2)
    style_ax(ax2, r"$\Delta R$", r"$P_{\Lambda\bar{\Lambda}}$ (inclusive)",
             "The bias: fit sees Gaussian $\\times\\, f_{\\rm sig}$")
    ax2.legend(**{**LEGEND_KW, "fontsize": 9}, loc="upper right")
    payload["signal_fraction_vs_dr"] = f_sig_dr

    fig.suptitle("Can the Gaussian fit recover the true decoherence scale?")
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    brand(fig, note=f"pp sqrt(s)=200 GeV - {pa.n_events // 1000}k events - "
                    f"seed {pa.seed} - replay")
    save_study("decoherence_closure", fig, payload, args.output)
