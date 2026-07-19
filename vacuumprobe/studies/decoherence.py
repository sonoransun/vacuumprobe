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
from .runner import (
    get_pair_arrays, replay_correlations, sample_costheta_from_P,
    save_study, _style_ax, _LEGEND_KW, _FONT,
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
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
    ax1.plot([0, 3], [0, 3], "k--", lw=1.2, label="perfect closure")
    if len(ok):
        ax1.errorbar(t, fvals, yerr=ferrs, fmt="o", color="royalblue",
                     markersize=8, capsize=4,
                     label="Gaussian fit to inclusive")
    _style_ax(ax1, r"$\sigma_{\rm true}$ (injected)",
              r"$\sigma_{\rm fit}$ (recovered)",
              "Decoherence-scale closure test")
    ax1.set_xlim(0, 3)
    ax1.set_ylim(0, 3)
    ax1.legend(**_LEGEND_KW)

    # ── Panel 2: the bias mechanism ──
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(SIGMA_TRUE)))
    for (s_true, _, _), c in zip(fits, colors):
        p_vals, p_errs = curves[s_true]
        ax2.errorbar(dr_c, p_vals, yerr=p_errs, fmt="o-", color=c,
                     markersize=4, lw=1.2, capsize=2,
                     label=rf"$\sigma_{{\rm true}} = {s_true}$")
    # signal fraction shape on a twin axis
    f_sig_dr = np.array([
        (pa.same_origin & m).sum() / max(m.sum(), 1) for m in bin_masks
    ])
    ax2b = ax2.twinx()
    ax2b.fill_between(dr_c, f_sig_dr, color="0.75", alpha=0.35, step="mid")
    ax2b.set_ylabel(r"signal fraction $f_{\rm sig}(\Delta R)$ (shaded)",
                    fontsize=10, color="0.4")
    ax2b.tick_params(labelsize=9, colors="0.4")
    ax2b.set_ylim(0, 1.05)
    ax2.axhline(0, color="0.55", ls="--", lw=0.8)
    _style_ax(ax2, r"$\Delta R$", r"$P_{\Lambda\bar{\Lambda}}$ (inclusive)",
              "Inclusive P($\\Delta R$) = Gaussian $\\times f_{\\rm sig}$")
    ax2.legend(**{**_LEGEND_KW, "fontsize": 8.5})
    payload["signal_fraction_vs_dr"] = f_sig_dr

    fig.suptitle("Can the Gaussian fit recover the true decoherence scale?",
                 fontsize=_FONT["suptitle"], fontweight="bold")
    fig.tight_layout()
    save_study("decoherence_closure", fig, payload, args.output)
