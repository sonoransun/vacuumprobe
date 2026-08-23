"""
Study: global Lambda polarization from vorticity in min-bias Au+Au.

Regenerates heavy-ion events and MEASURES the vorticity-driven global
polarization that collisions.py injects: every Lambda and Lambda-bar
spin gets an offset of magnitude (35/16) * P0 * b_frac along the event
angular momentum J_hat = (-sin psi, cos psi, 0). The standard estimator
P_hat = 3 <cos theta*> / alpha is built from the physical decay
daughters against the true J_hat, binned in impact parameter, and
checked against the analytic line and against the truth spin
projection. The 35/16 prefactor exists so the LAMBDA-YIELD-weighted
mean equals P0: yield ~ n_coll ~ (1-b^2)^2 anti-correlates with b
(E[(1-u)^2] = 1/3, E[(1-u)^2 sqrt(u)] = 16/105 for b = sqrt(u)).

The physics contrast with the rest of the package: vorticity polarizes
Lambda and Lambda-bar with the SAME sign along a common event axis,
whereas the vacuum-pair observable is a pair-wise correlation with no
preferred lab direction.
"""

from __future__ import annotations

import time

import numpy as np
import matplotlib.pyplot as plt

from ..analysis import SpinCorrelationAnalyzer
from ..collisions import CollisionSimulator
from ..config import auau_200gev
from ..observables import daughter_rest_frame_direction
from ..particles import ALPHA_LAMBDA, ALPHA_LAMBDA_BAR
from ..plotstyle import (
    COLORS, LEGEND_KW, brand, ref_line, style_ax, zero_line,
)
from .runner import save_study

PREFACTOR = 35.0 / 16.0
N_BINS = 5


def _linfit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Unweighted per-particle linear fit; slope and its error."""
    coeffs, cov = np.polyfit(x, y, 1, cov=True)
    return float(coeffs[0]), float(np.sqrt(cov[0][0]))


def run(args) -> None:
    t0 = time.time()
    # Heavy-ion events cost ~100x a pp event but yield ~13 accepted
    # Lambdas each; events//25 (not //100) buys the statistics that give
    # the slope validation ~4 sigma at the default --events.
    n_events = max(3000, args.events // 25)
    seed = args.seed

    cfg = auau_200gev(n_events, seed=seed)
    sim = CollisionSimulator(cfg)
    analyzer = SpinCorrelationAnalyzer(cfg)
    P0 = cfg.heavy_ion.global_polarization

    print(f"    Au+Au min-bias: {n_events} events ...")
    # Generate one event at a time and reduce immediately — full events
    # (~1000 particles each) are too heavy to hold in memory at this count.
    b_arr, ct_arr, truth_arr, is_lam = [], [], [], []
    for i in range(n_events):
        ev = sim.generate_event(i)
        psi = ev.reaction_plane_psi
        j_hat = np.array([-np.sin(psi), np.cos(psi), 0.0])
        for p in ev.lambdas + ev.lambda_bars:
            if not analyzer.passes_cuts(p):
                continue
            v, nrm = daughter_rest_frame_direction(p)
            if nrm < 1e-12:
                continue
            b_arr.append(ev.impact_parameter_frac)
            ct_arr.append(float(np.dot(v, j_hat)) / nrm)
            truth_arr.append(float(np.dot(p.spin.polarization_vector, j_hat)))
            is_lam.append(p.particle_data.pdg_id > 0)
        if (i + 1) % max(1, n_events // 20) == 0:
            print(f"    generating: {100 * (i + 1) / n_events:5.1f}%",
                  end="\r")
    print()

    b = np.array(b_arr)
    ct = np.array(ct_arr)
    truth = np.array(truth_arr)
    lam = np.array(is_lam, dtype=bool)
    n_acc = len(b)

    # Per-particle estimator: E[cos theta*] = (alpha/3) * s . J_hat, so
    # p_i = 3 cos(theta*_i) / alpha estimates the projection s . J_hat.
    alpha = np.where(lam, ALPHA_LAMBDA, ALPHA_LAMBDA_BAR)
    p_hat = 3.0 * ct / alpha

    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    idx = np.clip(np.digitize(b, edges) - 1, 0, N_BINS - 1)

    def _binned(values: np.ndarray, mask: np.ndarray):
        means, errs, counts = [], [], []
        for k in range(N_BINS):
            sel = mask & (idx == k)
            n = int(sel.sum())
            counts.append(n)
            if n < 2:
                means.append(np.nan)
                errs.append(np.nan)
                continue
            means.append(float(values[sel].mean()))
            errs.append(float(values[sel].std() / np.sqrt(n)))
        return np.array(means), np.array(errs), np.array(counts)

    all_mask = np.ones(n_acc, dtype=bool)
    b_centers = np.array([float(b[idx == k].mean()) if (idx == k).any()
                          else 0.5 * (edges[k] + edges[k + 1])
                          for k in range(N_BINS)])

    P_lam, P_lam_err, N_lam = _binned(p_hat, lam)
    P_lbar, P_lbar_err, N_lbar = _binned(p_hat, ~lam)
    T_all, T_all_err, N_all = _binned(truth, all_mask)

    # Yield-weighted (= per-particle) means and the truth cross-check
    def _mean_sem(v: np.ndarray) -> tuple[float, float]:
        return float(v.mean()), float(v.std() / np.sqrt(len(v)))

    mean_lam, err_lam = _mean_sem(p_hat[lam])
    mean_lbar, err_lbar = _mean_sem(p_hat[~lam])
    mean_all, err_all = _mean_sem(p_hat)
    tmean_all, terr_all = _mean_sem(truth)

    slope_meas, slope_meas_err = _linfit(b, p_hat)
    slope_truth, slope_truth_err = _linfit(b, truth)

    # Analytic per-bin yield share: dN/db ~ 2b (1-b^2)^2, so the share of
    # bin [a, c] is (1-a^2)^3 - (1-c^2)^3 (total integral 1/3 divides out).
    share = np.array([(1 - edges[k] ** 2) ** 3 - (1 - edges[k + 1] ** 2) ** 3
                      for k in range(N_BINS)])
    yield_analytic = share * n_acc

    # ── Validation ──
    z_mean = (mean_all - P0) / err_all
    z_truth = (tmean_all - P0) / terr_all
    diff = mean_lam - mean_lbar
    diff_err = float(np.hypot(err_lam, err_lbar))
    checks = {
        "mean_within_3sigma_of_P0": bool(abs(mean_all - P0) < 3 * err_all),
        "truth_mean_within_3sigma_of_P0":
            bool(abs(tmean_all - P0) < 3 * terr_all),
        "slope_positive_truth": bool(slope_truth > 0),
        "lambda_lambdabar_consistent": bool(abs(diff) < 3 * diff_err),
    }
    elapsed = time.time() - t0
    print(f"    accepted: {n_acc} ({int(lam.sum())} L, {int((~lam).sum())} "
          f"Lbar) in {elapsed:.0f}s")
    print(f"    <P_hat>  = {mean_all:+.5f} +/- {err_all:.5f}  "
          f"(target P0 = {P0}, off by {z_mean:+.1f} sigma)")
    print(f"    <s.J>    = {tmean_all:+.5f} +/- {terr_all:.5f}  "
          f"(truth, off by {z_truth:+.1f} sigma)")
    print(f"    slope    = {slope_meas:+.4f} +/- {slope_meas_err:.4f} "
          f"(estimator), {slope_truth:+.4f} +/- {slope_truth_err:.4f} "
          f"(truth; analytic {PREFACTOR * P0:.4f})")
    print(f"    L vs Lbar: {mean_lam:+.5f} vs {mean_lbar:+.5f} "
          f"(diff {diff / diff_err:+.1f} sigma)")
    for name, ok in checks.items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}")

    # ── Figure ──
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    b_line = np.linspace(0.0, 1.0, 100)
    s1 = COLORS["s1"]

    ax = axes[0]
    ax.plot(b_line, PREFACTOR * P0 * b_line, linestyle=(0, (4, 4)), lw=1.8,
            color=COLORS["accent"], zorder=2)
    ax.annotate("analytic\n" + r"$\frac{35}{16}\,P_0\,b$",
                xy=(0.59, PREFACTOR * P0 * 0.59), xytext=(0, 7),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=9.5, color=COLORS["accent"], linespacing=1.35)
    ax.plot(b_centers, T_all, linestyle=":", lw=1.0, color=COLORS["muted"],
            marker="^", markersize=4.5, mfc=COLORS["ink"],
            mec=COLORS["ink"], zorder=3, label="truth spin projection")
    ax.errorbar(b_centers - 0.014, P_lam, yerr=P_lam_err, fmt="o",
                color=s1, markersize=7, capsize=2.5,
                markeredgecolor=COLORS["surface"], markeredgewidth=1,
                zorder=4,
                label=r"$\Lambda$   ($\hat{P} = 3\langle\cos\theta^*\rangle/\alpha$)")
    ax.errorbar(b_centers + 0.014, P_lbar, yerr=P_lbar_err, fmt="o",
                color=s1, markersize=7, capsize=2.5, mfc="none",
                markeredgewidth=1.2, zorder=4, label=r"$\bar{\Lambda}$")
    zero_line(ax)
    ax.set_xlim(0, 1)
    # Headroom so the annotation clears the tallest error bars
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 0.30 * (ymax - ymin))
    ax.text(0.03, 0.97,
            "vorticity aligns $\\Lambda$ and $\\bar{\\Lambda}$ with the "
            "same sign along $\\hat{J}$\n— unlike the pair-correlation "
            "signal, which has no lab axis",
            transform=ax.transAxes, va="top", fontsize=9.5,
            color=COLORS["ink2"], linespacing=1.45)
    style_ax(ax, r"Impact parameter $b/b_{\max}$",
             r"Global polarization $P_{\hat{J}}$",
             "Polarization grows toward peripheral")
    ax.legend(**{**LEGEND_KW, "fontsize": 9}, loc="lower left")

    ax = axes[1]
    xpos = np.arange(3)
    vals = [mean_lam, mean_lbar, mean_all]
    errs = [err_lam, err_lbar, err_all]
    tvals = [_mean_sem(truth[lam]), _mean_sem(truth[~lam]),
             (tmean_all, terr_all)]
    colors = [s1, s1, COLORS["ink"]]
    for x, v, e, c in zip(xpos, vals, errs, colors):
        open_marker = (x == 1)
        ax.errorbar([x], [v], yerr=[e], fmt="o", color=c, markersize=9,
                    capsize=3, mfc="none" if open_marker else c,
                    markeredgecolor=c if open_marker else COLORS["surface"],
                    markeredgewidth=1.2 if open_marker else 1, zorder=4)
    ax.errorbar(xpos + 0.18, [t[0] for t in tvals],
                yerr=[t[1] for t in tvals], fmt="D", color=COLORS["ink"],
                markersize=4.5, capsize=2, zorder=3)
    ax.annotate("truth spin\n(cross-check)",
                xy=(xpos[0] + 0.18, tvals[0][0] - tvals[0][1]),
                xytext=(0, -8), textcoords="offset points", ha="center",
                va="top", fontsize=8.5, color=COLORS["ink2"],
                linespacing=1.35)
    ref_line(ax, P0, label=rf"target $P_0$ = {100 * P0:.0f}%",
             color=COLORS["accent"], x=0.995, va="top")
    zero_line(ax)
    ax.set_xticks(xpos)
    ax.set_xticklabels([r"$\Lambda$", r"$\bar{\Lambda}$", "combined"])
    # Right margin wide enough that the ref-line label clears the
    # combined-group truth diamond and its error bar.
    ax.set_xlim(-0.7, 2.95)
    # Headroom above the data so the inset sits over empty space
    tops = ([v + e for v, e in zip(vals, errs)]
            + [t[0] + t[1] for t in tvals] + [P0])
    bots = ([v - e for v, e in zip(vals, errs)]
            + [t[0] - t[1] for t in tvals] + [0.0])
    span = max(tops) - min(bots)
    ax.set_ylim(min(bots) - 0.14 * span, max(tops) + 0.75 * span)
    style_ax(ax, None, r"Yield-weighted $\langle P_{\hat{J}}\rangle$",
             r"Min-bias average recovers $P_0$")

    # Inset: the (1-b^2)^2 yield weighting that tames peripheral bins
    ins = ax.inset_axes([0.06, 0.63, 0.42, 0.30])
    ins.set_facecolor(COLORS["surface"])
    ins.bar(0.5 * (edges[:-1] + edges[1:]), N_all, width=0.17,
            facecolor=s1, alpha=0.35)
    ins.bar(0.5 * (edges[:-1] + edges[1:]), N_all, width=0.17,
            facecolor="none", edgecolor=s1, linewidth=1.0)
    ins.plot(0.5 * (edges[:-1] + edges[1:]), yield_analytic, linestyle=":",
             lw=1.0, color=COLORS["muted"], marker=".", markersize=5,
             mfc=COLORS["ink"], mec=COLORS["ink"])
    for spine in ins.spines.values():
        spine.set_visible(True)
        spine.set_color(COLORS["axis"])
        spine.set_linewidth(0.8)
    ins.set_title(r"$\Lambda$ yield / bin $\propto (1-b^2)^2$", fontsize=8,
                  color=COLORS["ink2"])
    ins.set_xlabel(r"$b/b_{\max}$", fontsize=8, color=COLORS["ink2"])
    ins.set_yticks([])
    ins.tick_params(labelsize=7, colors=COLORS["axis"],
                    labelcolor=COLORS["muted"])

    fig.suptitle(r"Vorticity: global $\Lambda$ polarization in min-bias "
                 "Au+Au 200 GeV")
    fig.tight_layout(rect=(0, 0.045, 1, 0.94))
    brand(fig, note=f"Au+Au sqrt(s)=200 GeV min-bias - {n_events} events - "
                    f"seed {seed}")

    payload = {
        "seed": seed, "n_events": n_events, "events_arg": args.events,
        "P0": P0, "prefactor": PREFACTOR,
        "alpha_lambda": ALPHA_LAMBDA, "alpha_lambda_bar": ALPHA_LAMBDA_BAR,
        "n_accepted": n_acc,
        "n_accepted_lambda": int(lam.sum()),
        "n_accepted_lambda_bar": int((~lam).sum()),
        "bin_edges": edges, "bin_mean_b": b_centers,
        "bin_counts_lambda": N_lam, "bin_counts_lambda_bar": N_lbar,
        "P_hat_lambda": P_lam, "P_hat_lambda_err": P_lam_err,
        "P_hat_lambda_bar": P_lbar, "P_hat_lambda_bar_err": P_lbar_err,
        "truth_projection": T_all, "truth_projection_err": T_all_err,
        "bin_counts_all": N_all, "yield_analytic": yield_analytic,
        "mean_P_hat_lambda": [mean_lam, err_lam],
        "mean_P_hat_lambda_bar": [mean_lbar, err_lbar],
        "mean_P_hat_all": [mean_all, err_all],
        "mean_truth_all": [tmean_all, terr_all],
        "slope_estimator": [slope_meas, slope_meas_err],
        "slope_truth": [slope_truth, slope_truth_err],
        "slope_analytic": PREFACTOR * P0,
        "validation": checks,
        "elapsed_seconds": elapsed,
        "note": ("P_hat = 3<cos theta*>/alpha against the true J_hat; "
                 "the 35/16 prefactor makes the yield-weighted mean equal "
                 "P0 because yield ~ (1-b^2)^2 anti-correlates with b. "
                 "Truth projection sits slightly below the analytic line "
                 "where |spin + offset| clips at unit length."),
    }
    save_study("vorticity", fig, payload, args.output)
