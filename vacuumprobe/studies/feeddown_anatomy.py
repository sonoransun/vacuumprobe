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
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

from ..config import SpinParams
from ..spin import expected_correlation_su6
from .runner import get_pair_arrays, sample_costheta_from_P, save_study
from ..plotstyle import COLORS, LEGEND_KW, brand, ref_line, style_ax
from ..observables import extract_polarization


def _bar(ax, x, height, color, width=0.55, **kw):
    """House bar: series fill at alpha 0.35 with a solid series edge."""
    return ax.bar(x, height, width=width, facecolor=to_rgba(color, 0.35),
                  edgecolor=color, linewidth=1.5, **kw)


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
        "P-P": (~fd1 & ~fd2, 1.0, COLORS["s1"]),
        "P-F": ((fd1 ^ fd2), depol, COLORS["s2"]),
        "F-F": (fd1 & fd2, depol ** 2, COLORS["s3"]),
    }
    expected_frac = {"P-P": (1 - f_fd) ** 2,
                     "P-F": 2 * f_fd * (1 - f_fd),
                     "F-F": f_fd ** 2}

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
    payload: dict = {"n_events": pa.n_events, "seed": pa.seed,
                     "feeddown_fraction": f_fd,
                     "n_same_origin_short": int(len(idx)),
                     "mean_decoherence": d_mean, "classes": {}}

    # ── Panel A: class fractions ──
    ax = axes[0]
    names = list(classes)
    obs_frac = [classes[n][0].mean() for n in names]
    x = np.arange(len(names))
    for xi, n, v in zip(x, names, obs_frac):
        c = classes[n][2]
        _bar(ax, xi, v, c)
        # Direct value label, clear of both the bar and the analytic dash
        ax.annotate(f"{v:.3f}", (xi, max(v, expected_frac[n])), xytext=(0, 5),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=9.5, color=c, fontweight="semibold")
        # Analytic expectation as a short dashed rule across the bar
        ax.hlines(expected_frac[n], xi - 0.36, xi + 0.36,
                  color=COLORS["ink2"], linestyle=(0, (4, 3)), linewidth=1.3,
                  zorder=4)
    ax.text(0.97, 0.96,
            "dashes: analytic $(1{-}f)^2$, $2f(1{-}f)$, $f^2$",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9.5, color=COLORS["ink2"])
    ax.set_xticks(x)
    ax.set_xticklabels(["primary-\nprimary", "primary-\nfeeddown",
                        "feeddown-\nfeeddown"])
    for tick, n in zip(ax.get_xticklabels(), names):
        tick.set_color(classes[n][2])
    ax.set_ylim(0, 0.68)
    style_ax(ax, None, "Fraction of same-origin pairs",
             f"Pair composition at $f_{{fd}} = {f_fd}$")

    # ── Panel B: per-class P and stacked ensemble contribution ──
    ax = axes[1]
    total = 0.0
    bottom = 0.0
    seg_info = []
    for n in names:
        mask, factor, color = classes[n]
        p_class = (1.0 / 3.0) * factor * float(decoh[mask].mean()) \
            if mask.sum() else 0.0
        contrib = p_class * mask.mean()
        _bar(ax, 0, contrib, color, width=0.36, bottom=bottom)
        seg_info.append((n, color, p_class, float(mask.mean()),
                         bottom + contrib / 2))
        bottom += contrib
        total += contrib
        payload["classes"][n] = {
            "fraction": float(mask.mean()),
            "expected_fraction": expected_frac[n],
            "P_class": p_class,
            "contribution": contrib,
        }
    analytic = expected_correlation_su6(f_fd) * d_mean
    ref_line(ax, analytic,
             rf"analytic SU(6)$\times\langle D\rangle$ = {analytic:.3f}",
             color=COLORS["ink2"], va="top")
    ax.text(0.26, total + 0.004, f"MC sum = {total:.3f}", ha="left",
            va="bottom", fontsize=11, color=COLORS["ink"])
    # Direct segment labels, upper left, stacked in the bar's own order
    for i, (n, color, p_class, weight, _y) in enumerate(reversed(seg_info)):
        ax.text(0.03, 0.97 - 0.055 * i,
                rf"{n}: $P$ = {p_class:.3f}, weight {weight:.2f}",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=9.5, color=color)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(0, 0.24)
    ax.set_xticks([])
    style_ax(ax, None, r"Contribution to $\langle P\rangle$ (signal)",
             "Stacked ensemble average")
    payload["ensemble_P"] = total
    payload["analytic_P"] = analytic

    # ── Panel C: per-class angular distributions ──
    ax = axes[2]
    bins = np.linspace(-1, 1, 21)
    handles, labels, label_colors = [], [], []
    for n in names:
        mask, factor, color = classes[n]
        if mask.sum() < 50:
            continue
        P_class_pairs = (1.0 / 3.0) * factor * decoh[mask]
        cts = sample_costheta_from_P(P_class_pairs, rng, oversample=25)
        Pfit, _ = extract_polarization(cts)
        ax.hist(cts, bins=bins, histtype="step", lw=1.8, density=True,
                color=color)
        handles.append(Line2D([], [], color=color, lw=1.8))
        labels.append(rf"{n}  (fit $P$ = {Pfit:.3f})")
        label_colors.append(color)
    ax.axhline(0.5, color=COLORS["muted"], linestyle=(0, (2, 3)),
               linewidth=1.0, zorder=1)
    ax.set_ylim(0.36, 0.64)
    style_ax(ax, r"$\cos\theta^*$", "Normalized density",
             "Per-class angular distributions")
    ax.legend(handles, labels,
              **{**LEGEND_KW, "labelcolor": label_colors},
              loc="lower center", ncols=3, columnspacing=1.2)

    fig.suptitle("Feed-down anatomy: 1/3 depolarization through the ensemble")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    brand(fig, note=f"pp sqrt(s)=200 GeV - {pa.n_events:,} events"
                    f" - seed {pa.seed}")
    save_study("feeddown_anatomy", fig, payload, args.output)
