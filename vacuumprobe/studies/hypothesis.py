"""
Study: what would STAR have seen under different vacuum-pair spin states?

Replays the base run under the ALIGNED (triplet), SINGLET (quantum, P=-1,
and classical polarization-vector, P=-1/3) and UNCORRELATED hypotheses,
and compares the resulting angular distributions, short-range P and
P(Delta_R) against the STAR measurement. The sign of the measured slope
discriminates the hypotheses unambiguously; the quantum-vs-classical
singlet gap is a Bell-type distinction the classical model cannot close.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from ..config import PairSpinHypothesis
from ..observables import extract_polarization
from ..plotstyle import COLORS, LEGEND_KW, brand, ref_line, style_ax, zero_line
from ..spin import expected_correlation_su6
from .runner import (
    HYP_COLORS, STAR_ERR, STAR_P,
    get_pair_arrays, replay_correlations, sample_costheta_from_P,
    save_study, truth_estimate,
)

H = PairSpinHypothesis


def _label(ax, x, y, text, color, ha="left", va="center", size=9.5):
    """Direct series label in the series color (house rule: no legend)."""
    ax.annotate(text, (x, y), ha=ha, va=va, fontsize=size, color=color)


def run(args) -> None:
    pa = get_pair_arrays(args.events, args.seed)
    rng = np.random.default_rng(args.seed + 1000)
    short = pa.is_short

    scenarios = [
        ("aligned", dict(hypothesis=H.ALIGNED), HYP_COLORS[H.ALIGNED], "-"),
        ("singlet (quantum)", dict(hypothesis=H.SINGLET, quantum_singlet=True),
         HYP_COLORS[H.SINGLET], "-"),
        ("singlet (classical)", dict(hypothesis=H.SINGLET, quantum_singlet=False),
         HYP_COLORS[H.SINGLET], "--"),
        ("uncorrelated", dict(hypothesis=H.UNCORRELATED),
         HYP_COLORS[H.UNCORRELATED], "-"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4))
    payload: dict = {"n_events": pa.n_events, "seed": pa.seed,
                     "n_short_pairs": int(short.sum()), "scenarios": {}}

    # ── Panel A: short-range cos(theta*) distributions ──
    ax = axes[0]
    bins = np.linspace(-1, 1, 21)
    P_by_scenario = {}
    for name, kw, color, ls in scenarios:
        P = replay_correlations(pa, rng, **kw)
        P_by_scenario[name] = P
        cts = sample_costheta_from_P(P[short], rng, oversample=25)
        ax.hist(cts, bins=bins, histtype="step", lw=1.8, density=True,
                color=color, ls=ls, label=name)
    ax.set_ylim(0.32, 0.70)
    ref_line(ax, 0.5)
    _label(ax, 0.97, 0.4835, "isotropic (1/2)", COLORS["muted"], ha="right",
           size=8.5)
    style_ax(ax, r"$\cos\theta^*$", r"$(1/N)\,dN/d\cos\theta^*$",
             "Short-range angular distribution")
    ax.legend(**LEGEND_KW, loc="upper left")

    # ── Panel B: inclusive short-range P per scenario vs STAR ──
    ax = axes[1]
    ax.axhspan(STAR_P - STAR_ERR, STAR_P + STAR_ERR, color=COLORS["star"],
               alpha=0.10, lw=0)
    for x, (name, kw, color, ls) in enumerate(scenarios):
        P = P_by_scenario[name]
        cts = sample_costheta_from_P(P[short], rng, oversample=25)
        Pfit, Perr_over = extract_polarization(cts)
        # the honest per-pair error (oversampling shrinks only decay noise)
        _, Perr = truth_estimate(P[short])
        open_marker = ls == "--"
        ax.errorbar(x, Pfit, yerr=max(Perr, Perr_over), fmt="o",
                    color=color, markersize=7, capsize=2.5,
                    markerfacecolor=COLORS["surface"] if open_marker else color,
                    markeredgecolor=color if open_marker else COLORS["surface"],
                    markeredgewidth=1.4 if open_marker else 1.0)
        payload["scenarios"][name] = {
            "P_short_fit": Pfit,
            "P_short_truth": truth_estimate(P[short])[0],
        }
    zero_line(ax)
    ref_line(ax, STAR_P, f"STAR {STAR_P} ± {STAR_ERR:.3f}",
             color=COLORS["star"], va="top")
    p_su6 = expected_correlation_su6()
    ref_line(ax, p_su6, f"SU(6) intrinsic ({p_su6:.3f})", x=0.40)
    ref_line(ax, -1.0 / 3.0, "classical-vector bound ($-1/3$)", va="top")
    ax.set_xlim(-0.7, 3.7)
    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels([s[0].replace(" (", "\n(") for s in scenarios],
                       fontsize=9.5, color=COLORS["ink2"])
    style_ax(ax, None, r"$P_{\Lambda\bar{\Lambda}}$ (short-range, inclusive)",
             "Hypothesis discrimination vs STAR")

    # ── Panel C: P(Delta_R) truth curves ──
    ax = axes[2]
    dr_edges = np.linspace(0, 3.0, 11)
    dr_c = 0.5 * (dr_edges[:-1] + dr_edges[1:])
    bin_w = dr_edges[1] - dr_edges[0]
    offsets = (-0.06, -0.02, 0.02, 0.06)  # stagger: bars never overprint
    for (name, kw, color, ls), dx in zip(scenarios, offsets):
        P = P_by_scenario[name]
        means, errs = [], []
        for k in range(len(dr_edges) - 1):
            m = (pa.delta_r >= dr_edges[k]) & (pa.delta_r < dr_edges[k + 1])
            mu, sem = truth_estimate(P[m]) if m.sum() > 10 else (0.0, 0.0)
            means.append(mu)
            errs.append(sem)
        ax.errorbar(dr_c + dx * bin_w, means, yerr=errs, fmt="o",
                    color=color, ls=ls, markersize=4.5, lw=1.6, capsize=2.5,
                    markeredgecolor=COLORS["surface"], markeredgewidth=0.8)
        payload["scenarios"][name]["P_vs_dr"] = means
    payload["dr_centers"] = dr_c
    zero_line(ax)
    ax.errorbar([0.3], [STAR_P], yerr=[STAR_ERR], fmt="D",
                color=COLORS["star"], markersize=7, capsize=2.5, zorder=5,
                markeredgecolor=COLORS["surface"], markeredgewidth=1.0)
    _label(ax, 0.42, STAR_P + 0.02, "STAR (short-range)", COLORS["star"],
           size=9)
    _label(ax, 0.95, 0.11, "aligned", HYP_COLORS[H.ALIGNED])
    _label(ax, 0.32, -0.615, "singlet (quantum)", HYP_COLORS[H.SINGLET])
    _label(ax, 0.02, -0.115, "singlet (classical)", HYP_COLORS[H.SINGLET],
           size=9)
    _label(ax, 0.50, -0.055, "uncorrelated", HYP_COLORS[H.UNCORRELATED])
    ax.set_ylim(-0.68, 0.32)
    style_ax(ax, r"$\Delta R$", r"$P_{\Lambda\bar{\Lambda}}$ (truth)",
             "Correlation vs separation")

    fig.suptitle(
        "Vacuum pair spin hypothesis: what the measurement would have seen")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    brand(fig, note=f"pp sqrt(s)=200 GeV - {pa.n_events:,} events - "
                    f"seed {pa.seed} - replay engine")
    save_study("hypothesis", fig, payload, args.output)
