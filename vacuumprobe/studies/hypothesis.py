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
from ..spin import expected_correlation_su6
from .runner import (
    HYP_COLORS, STAR_ERR, STAR_P,
    get_pair_arrays, replay_correlations, sample_costheta_from_P,
    save_study, truth_estimate, _style_ax, _LEGEND_KW, _FONT,
)

H = PairSpinHypothesis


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

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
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
        ax.hist(cts, bins=bins, histtype="step", lw=2, density=True,
                color=color, ls=ls, label=name)
    ax.axhline(0.5, color="0.6", ls=":", lw=0.8)
    _style_ax(ax, r"$\cos\theta^*$", r"$(1/N)\,dN/d\cos\theta^*$",
              "Short-range angular distribution")
    ax.legend(**_LEGEND_KW)

    # ── Panel B: inclusive short-range P per scenario vs STAR ──
    ax = axes[1]
    for x, (name, kw, color, ls) in enumerate(scenarios):
        P = P_by_scenario[name]
        cts = sample_costheta_from_P(P[short], rng, oversample=25)
        Pfit, Perr_over = extract_polarization(cts)
        # the honest per-pair error (oversampling shrinks only decay noise)
        _, Perr = truth_estimate(P[short])
        marker = "o" if ls == "-" else "s"
        ax.errorbar(x, Pfit, yerr=max(Perr, Perr_over), fmt=marker,
                    color=color, markersize=10, capsize=5,
                    markerfacecolor="none" if ls == "--" else color)
        payload["scenarios"][name] = {
            "P_short_fit": Pfit,
            "P_short_truth": truth_estimate(P[short])[0],
        }
    ax.axhspan(STAR_P - STAR_ERR, STAR_P + STAR_ERR, color="orange",
               alpha=0.25, label=f"STAR: {STAR_P} ± {STAR_ERR:.3f}")
    ax.axhline(0, color="0.55", ls="--", lw=0.8)
    p_su6 = expected_correlation_su6()
    ax.axhline(p_su6, color="purple", ls=":", lw=1.2,
               label=f"SU(6) intrinsic ({p_su6:.3f})")
    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels([s[0].replace(" (", "\n(") for s in scenarios],
                       fontsize=9)
    _style_ax(ax, None, r"$P_{\Lambda\bar{\Lambda}}$ (short-range, inclusive)",
              "Hypothesis discrimination vs STAR")
    ax.legend(**_LEGEND_KW, loc="lower right")

    # ── Panel C: P(Delta_R) truth curves ──
    ax = axes[2]
    dr_edges = np.linspace(0, 3.0, 11)
    dr_c = 0.5 * (dr_edges[:-1] + dr_edges[1:])
    for name, kw, color, ls in scenarios:
        P = P_by_scenario[name]
        means, errs = [], []
        for k in range(len(dr_edges) - 1):
            m = (pa.delta_r >= dr_edges[k]) & (pa.delta_r < dr_edges[k + 1])
            mu, sem = truth_estimate(P[m]) if m.sum() > 10 else (0.0, 0.0)
            means.append(mu)
            errs.append(sem)
        ax.errorbar(dr_c, means, yerr=errs, fmt="o", color=color, ls=ls,
                    markersize=4, lw=1.4, label=name)
        payload["scenarios"][name]["P_vs_dr"] = means
    payload["dr_centers"] = dr_c
    ax.errorbar([0.3], [STAR_P], yerr=[STAR_ERR], fmt="s", color="orange",
                markersize=9, capsize=5, zorder=5, label="STAR (short-range)")
    ax.axhline(0, color="0.55", ls="--", lw=0.8)
    _style_ax(ax, r"$\Delta R$", r"$P_{\Lambda\bar{\Lambda}}$ (truth)",
              "Correlation vs separation")
    ax.legend(**{**_LEGEND_KW, "fontsize": 8})

    fig.suptitle(
        "Vacuum pair spin hypothesis: what the measurement would have seen",
        fontsize=_FONT["suptitle"], fontweight="bold")
    fig.tight_layout()
    save_study("hypothesis", fig, payload, args.output)
