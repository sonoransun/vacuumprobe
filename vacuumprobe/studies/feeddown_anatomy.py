"""
Study: how does the Sigma0 1/3 depolarization propagate to the ensemble?

Same-origin short-range pairs are classified by MC truth into
primary-primary, primary-feeddown and feeddown-feeddown classes with
truth correlations (1/3), (1/3)d and (1/3)d^2, where d is the Sigma0
chain transfer (default +1/9). The class fractions, per-class
correlations and their stacked contribution to the ensemble average
validate expected_correlation_su6 from first principles:
<P> = (1/3) ((1-f) + f d)^2 <D>.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from ..config import SpinParams
from ..spin import expected_correlation_su6
from .runner import (
    get_pair_arrays, sample_costheta_from_P, save_study,
    _style_ax, _LEGEND_KW, _FONT,
)
from ..observables import extract_polarization


def run(args) -> None:
    pa = get_pair_arrays(args.events, args.seed)
    rng = np.random.default_rng(args.seed + 4000)

    defaults = SpinParams()
    f_fd = defaults.feeddown_fraction
    depol = defaults.sigma0_depolarization
    sigma = defaults.decoherence_scale

    same_short = pa.same_origin & pa.is_short
    idx = np.flatnonzero(same_short)
    decoh = np.exp(-pa.delta_r[idx] ** 2 / (2 * sigma ** 2))
    d_mean = float(decoh.mean())

    # Per-particle feed-down redraw at the study's f_fd
    is_feed = rng.random(pa.n_particles) < f_fd
    fd1 = is_feed[pa.i1[idx]]
    fd2 = is_feed[pa.i2[idx]]

    classes = {
        "P-P": (~fd1 & ~fd2, 1.0, "#2ca02c"),
        "P-F": ((fd1 ^ fd2), depol, "#ff7f0e"),
        "F-F": (fd1 & fd2, depol ** 2, "#d62728"),
    }
    expected_frac = {"P-P": (1 - f_fd) ** 2,
                     "P-F": 2 * f_fd * (1 - f_fd),
                     "F-F": f_fd ** 2}

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    payload: dict = {"n_events": pa.n_events, "seed": pa.seed,
                     "feeddown_fraction": f_fd,
                     "n_same_origin_short": int(len(idx)),
                     "mean_decoherence": d_mean, "classes": {}}

    # ── Panel A: class fractions ──
    ax = axes[0]
    names = list(classes)
    obs_frac = [classes[n][0].mean() for n in names]
    x = np.arange(len(names))
    ax.bar(x - 0.18, obs_frac, width=0.36, color=[classes[n][2] for n in names],
           alpha=0.85, label="Monte Carlo")
    ax.bar(x + 0.18, [expected_frac[n] for n in names], width=0.36,
           color="0.6", alpha=0.7, label="analytic $(1{-}f)^2, 2f(1{-}f), f^2$")
    ax.set_xticks(x)
    ax.set_xticklabels(["primary-\nprimary", "primary-\nfeeddown",
                        "feeddown-\nfeeddown"])
    _style_ax(ax, None, "Fraction of same-origin pairs",
              f"Pair composition at $f_{{fd}} = {f_fd}$", grid=False)
    ax.legend(**_LEGEND_KW)

    # ── Panel B: per-class P and stacked ensemble contribution ──
    ax = axes[1]
    total = 0.0
    bottom = 0.0
    for n in names:
        mask, factor, color = classes[n]
        p_class = (1.0 / 3.0) * factor * float(decoh[mask].mean()) \
            if mask.sum() else 0.0
        contrib = p_class * mask.mean()
        ax.bar(0, contrib, bottom=bottom, color=color, width=0.4,
               label=f"{n}: $P = {p_class:.3f}$, weight {mask.mean():.2f}")
        bottom += contrib
        total += contrib
        payload["classes"][n] = {
            "fraction": float(mask.mean()),
            "expected_fraction": expected_frac[n],
            "P_class": p_class,
            "contribution": contrib,
        }
    analytic = expected_correlation_su6(f_fd) * d_mean
    ax.axhline(analytic, color="k", ls="--", lw=1.5,
               label=f"analytic SU(6)$\\times\\langle D\\rangle$ = {analytic:.3f}")
    ax.set_xlim(-0.8, 0.8)
    ax.set_xticks([])
    _style_ax(ax, None, r"Contribution to $\langle P\rangle$ (signal)",
              "Stacked ensemble average", grid=False)
    ax.legend(**{**_LEGEND_KW, "fontsize": 8.5})
    payload["ensemble_P"] = total
    payload["analytic_P"] = analytic

    # ── Panel C: per-class angular distributions ──
    ax = axes[2]
    bins = np.linspace(-1, 1, 21)
    for n in names:
        mask, factor, color = classes[n]
        if mask.sum() < 50:
            continue
        P_class_pairs = (1.0 / 3.0) * factor * decoh[mask]
        cts = sample_costheta_from_P(P_class_pairs, rng, oversample=25)
        Pfit, _ = extract_polarization(cts)
        ax.hist(cts, bins=bins, histtype="step", lw=2, density=True,
                color=color, label=f"{n} (fit $P={Pfit:.3f}$)")
    ax.axhline(0.5, color="0.6", ls=":", lw=0.8)
    _style_ax(ax, r"$\cos\theta^*$", "Normalized",
              "Per-class angular distributions")
    ax.legend(**_LEGEND_KW)

    fig.suptitle("Feed-down anatomy: 1/3 depolarization through the ensemble",
                 fontsize=_FONT["suptitle"], fontweight="bold")
    fig.tight_layout()
    save_study("feeddown_anatomy", fig, payload, args.output)
