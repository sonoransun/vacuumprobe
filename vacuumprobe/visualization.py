"""
Visualization: publication-quality plots for spin correlations, angular
distributions, Schwinger mechanism, fragmentation, and collision comparisons.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from pathlib import Path
from typing import Optional

from .analysis import AnalysisResult
from .observables import angular_distribution_histogram
from .particles import ALPHA_LAMBDA, ALPHA_LAMBDA_BAR
from .schwinger import SchwingerProducer
from .spin import expected_correlation_su6
from .config import AnalysisCuts, SchwingerParams, LundParams, SpinParams

# ── Global style: single source of truth in plotstyle.py ────────────────
from .plotstyle import (
    COLORS as _PAL, SERIES as _SERIES, FONT as _FONT, LEGEND_KW as _LEGEND_KW,
    SYSTEM_COLORS as _COLORS, SYSTEM_MARKERS as _MARKERS,
    SYSTEM_LABELS as _LABELS, apply_style as _apply_style,
    style_ax as _style_ax, zero_line as _zero_line, ref_line as _ref_line,
    brand as _brand, save as _save,
)

_apply_style()


# ── Local helpers (figure construction only) ────────────────────────────

_STAMP_NAMES = {"pp": "pp", "ee": "ee", "heavy_ion": "AuAu"}


def _stamp(result: AnalysisResult) -> str:
    """ASCII run-stamp for brand(): system / energy / events."""
    name = _STAMP_NAMES.get(result.collision_type, result.collision_type)
    return (f"{name} sqrt(s) = {result.sqrt_s:g} GeV - "
            f"{result.n_events:,} events")


def _hist_fill(ax, data, bins, color, range=None, density=False,
               label=None, zorder=2):
    """House histogram: translucent fill + solid step edge in series color."""
    ax.hist(data, bins=bins, range=range, density=density,
            histtype="stepfilled", color=color, alpha=0.35,
            edgecolor="none", zorder=zorder)
    ax.hist(data, bins=bins, range=range, density=density,
            histtype="step", color=color, linewidth=1.5,
            label=label, zorder=zorder + 1)


def _no_data(ax, message):
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center",
            va="center", fontsize=12, color=_PAL["muted"])


_PT_KW = dict(markeredgecolor=_PAL["surface"], markeredgewidth=1)
_EB_KW = dict(**_PT_KW, elinewidth=1.2, capthick=1.1)  # errorbar variant


def _finish(fig, note, top=1.0):
    """Tight layout with footer margin, then the brand footer."""
    fig.tight_layout(rect=(0, 0.04, 1, top))
    _brand(fig, note=note)


# ═══════════════════════════════════════════════════════════════════════
#  1.  Angular distribution  (cos theta*)
# ═══════════════════════════════════════════════════════════════════════

def plot_angular_distribution(result: AnalysisResult,
                              pair_type: str = "LLbar",
                              output_path: Optional[Path] = None) -> Figure:
    """Angular distribution of Lambda decay products (STAR Fig. 2 analog).

    Shows the cos(theta*) distribution for short-range and long-range pairs.
    A non-flat slope indicates spin correlation; the sign and magnitude of the
    slope encode P_{Lambda1,Lambda2} via alpha1*alpha2*P.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    if pair_type == "LLbar":
        alpha_prod = ALPHA_LAMBDA * ALPHA_LAMBDA_BAR
        tex = r"$\Lambda\bar{\Lambda}$"
    elif pair_type == "LL":
        alpha_prod = ALPHA_LAMBDA * ALPHA_LAMBDA
        tex = r"$\Lambda\Lambda$"
    else:
        alpha_prod = ALPHA_LAMBDA_BAR * ALPHA_LAMBDA_BAR
        tex = r"$\bar{\Lambda}\bar{\Lambda}$"

    for ax, (label, data_key, p_key) in zip(
        [ax1, ax2],
        [("Short-range", "cos_theta_short", "P_short"),
         ("Long-range", "cos_theta_long", "P_long")],
    ):
        data = getattr(result, data_key).get(pair_type, np.array([]))
        n_key = data_key.replace("cos_theta", "n_pairs")
        n_pairs = getattr(result, n_key).get(pair_type, 0)

        _style_ax(ax, r"$\cos\theta^*$",
                  r"$(1/N)\;dN/d\cos\theta^*$", label)

        if len(data) < 10:
            _no_data(ax, "Insufficient statistics")
            continue

        centers, density, errors = angular_distribution_histogram(data)

        P, P_err = getattr(result, p_key).get(pair_type, (0, 1))
        x_fit = np.linspace(-1, 1, 200)
        y_fit = 0.5 * (1.0 + alpha_prod * P * x_fit)
        y_hi = 0.5 * (1.0 + alpha_prod * (P + P_err) * x_fit)
        y_lo = 0.5 * (1.0 + alpha_prod * (P - P_err) * x_fit)

        # Flat (P = 0) baseline
        _zero_line(ax, 0.5)

        # Expected slope for fully aligned pairs (short-range reference)
        if "Short" in label:
            y_third = 0.5 * (1.0 + alpha_prod * (1 / 3) * x_fit)
            ax.plot(x_fit, y_third, color=_PAL["muted"],
                    linestyle=(0, (4, 4)), linewidth=1.2, zorder=2)
            end = 0 if alpha_prod < 0 else -1
            ax.annotate(r"$P = 1/3$ (aligned)",
                        xy=(x_fit[end], y_third[end]),
                        ha="left" if end == 0 else "right",
                        xytext=(4 if end == 0 else -4, 4),
                        textcoords="offset points",
                        fontsize=9, color=_PAL["muted"])

        # Fit line + uncertainty band
        ax.fill_between(x_fit, y_lo, y_hi, color=_PAL["s2"], alpha=0.12,
                        linewidth=0, zorder=1)
        ax.plot(x_fit, y_fit, color=_PAL["s2"], linewidth=1.8, zorder=3)

        # Data
        ax.errorbar(centers, density, yerr=errors, fmt="o",
                    color=_PAL["ink"], markersize=6, linestyle="none",
                    capsize=2.5, zorder=4, **_EB_KW)

        # P readout — plain annotation, no box; opposite side from the
        # ascending end of the reference/fit lines.
        x_txt, ha = (0.03, "left") if alpha_prod > 0 else (0.97, "right")
        ax.annotate(f"$P = {P:.3f} \\pm {P_err:.3f}$",
                    xy=(x_txt, 0.96), xycoords="axes fraction",
                    ha=ha, va="top", fontsize=12, color=_PAL["s2"])
        ax.annotate(f"{n_pairs:,} pairs",
                    xy=(x_txt, 0.87), xycoords="axes fraction",
                    ha=ha, va="top", fontsize=9.5, color=_PAL["ink2"])

        ax.set_xlim(-1, 1)
        lo = min(0.34, float((density - errors).min()) - 0.02)
        hi = max(0.70, float((density + errors).max()) + 0.02)
        hi += 0.14 * (hi - lo)  # headroom for the P readout
        ax.set_ylim(lo, hi)

    fig.suptitle(
        f"{tex} angular distribution — "
        f"{_LABELS.get(result.collision_type, result.collision_type)} at "
        r"$\sqrt{s}$" + f" = {result.sqrt_s:g} GeV")
    _finish(fig, _stamp(result), top=0.93)
    _save(fig, output_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════
#  2.  Spin correlation vs pair separation  (P vs Delta R)
# ═══════════════════════════════════════════════════════════════════════

def plot_correlation_vs_separation(result: AnalysisResult,
                                   output_path: Optional[Path] = None) -> Figure:
    """P_{Lambda,Lambda-bar} vs Delta_R (STAR Fig. 4 analog).

    The signal is strongest at small separation and vanishes at large Delta_R,
    consistent with quantum decoherence during hadronization.
    """
    fig, ax = plt.subplots(figsize=(8, 5.8))

    pair_type = "LLbar"
    ctype = result.collision_type
    c_sys = _COLORS.get(ctype, _PAL["s1"])
    m_sys = _MARKERS.get(ctype, "o")
    has_data = (result.delta_r_bins is not None and
                pair_type in result.P_vs_delta_r)

    if has_data:
        dr = result.delta_r_bins
        P_vals, P_errs = result.P_vs_delta_r[pair_type]
        bin_w = (dr[1] - dr[0]) if len(dr) > 1 else 0.5

        _zero_line(ax)
        _ref_line(ax, 1 / 3, r"$P = 1/3$ (fully aligned)")
        _ref_line(ax, 0.181, "STAR 0.181", va="top")

        # Signal channel: filled system-colored points.  Bins with <= 10
        # pairs hold the (0.0, 1.0) placeholder — not measurements — so
        # they are left off the canvas (same threshold as the fit below).
        ok = P_errs < 0.9
        ax.errorbar(dr[ok], P_vals[ok], yerr=P_errs[ok], fmt=m_sys,
                    color=c_sys, markersize=7, linestyle="none",
                    capsize=2.5, zorder=5,
                    label=r"$\Lambda\bar{\Lambda}$ (signal channel)",
                    **_EB_KW)

        # Same-sign controls: open ctrl-tone markers, staggered x
        controls = [("LL", "o", -0.06, r"$\Lambda\Lambda$ control"),
                    ("LbarLbar", "^", 0.06, r"$\bar{\Lambda}\bar{\Lambda}$ control")]
        for ctrl, marker, off, lab in controls:
            if ctrl in result.P_vs_delta_r:
                Pc, Ec = result.P_vs_delta_r[ctrl]
                okc = Ec < 0.9
                ax.errorbar(dr[okc] + off * bin_w, Pc[okc], yerr=Ec[okc],
                            fmt=marker, markersize=6, markerfacecolor="none",
                            color=_PAL["ctrl"], linestyle="none",
                            capsize=2.5, elinewidth=1.2, capthick=1.1,
                            zorder=3, label=lab)

        # Decoherence fit: P(DR) = P0 * exp(-DR^2 / (2*s^2))
        from scipy.optimize import curve_fit

        def _gauss(x, P0, s):
            return P0 * np.exp(-x**2 / (2 * s**2))

        try:
            # Bins with <= 10 pairs are stored as the (0.0, 1.0) placeholder;
            # exclude them so the fit is not dragged through empty bins.
            mask = P_errs < 0.9
            if mask.sum() > 2:  # more points than fit parameters
                popt, _ = curve_fit(_gauss, dr[mask], P_vals[mask],
                                    p0=[0.2, 1.0], sigma=P_errs[mask],
                                    absolute_sigma=True, maxfev=5000)
                x_smooth = np.linspace(0, 3.5, 200)
                ax.plot(x_smooth, _gauss(x_smooth, *popt), color=_PAL["s3"],
                        linestyle=(0, (5, 3)), linewidth=1.8, zorder=4)
                ax.annotate("decoherence fit\n"
                            f"$P_0 = {popt[0]:.2f},\\ \\sigma = "
                            f"{abs(popt[1]):.2f}$",  # sigma enters squared
                            xy=(2.45, 0.045), ha="left", va="bottom",
                            fontsize=9.5, color=_PAL["s3"])
        except (RuntimeError, ValueError):
            pass

        # STAR data point: red diamond, direct-labeled
        ax.errorbar([0.3], [0.181], yerr=[0.041], fmt="D",
                    color=_PAL["star"], markersize=7.5, capsize=2.5,
                    zorder=6, **_EB_KW)
        ax.annotate("STAR", xy=(0.3, 0.181), xytext=(8, 7),
                    textcoords="offset points", fontsize=9.5,
                    color=_PAL["star"])

        ax.set_ylim(-0.2, 0.56)
        ax.legend(**_LEGEND_KW, loc="upper left")
    else:
        _no_data(ax, r"Insufficient $\Delta R$ data")

    _style_ax(ax, r"$\Delta R = \sqrt{\Delta y^2 + \Delta\phi^2}$",
              r"$P_{\Lambda_1\Lambda_2}$",
              "Spin correlation vs pair separation — "
              f"{_LABELS.get(ctype, ctype)}")
    ax.set_xlim(0, 3.5)
    _finish(fig, _stamp(result))
    _save(fig, output_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════
#  3.  Schwinger pair production rates
# ═══════════════════════════════════════════════════════════════════════

def plot_schwinger_rates(params: Optional[SchwingerParams] = None,
                         output_path: Optional[Path] = None) -> Figure:
    """Schwinger tunneling probability as a function of quark mass.

    Heavier quarks are exponentially suppressed:  P ~ exp(-pi m_q^2 / kappa).
    This is why strange quark pairs — and hence Lambda hyperons — are rarer
    than light-quark hadrons, but still observable at RHIC energies.
    """
    if params is None:
        params = SchwingerParams()

    fig, ax = plt.subplots(figsize=(8.5, 5.8))

    masses = np.linspace(0, 1.8, 400)
    rng = np.random.default_rng(0)
    producer = SchwingerProducer(params, rng)
    rates = producer.production_rate_vs_mass(masses)

    ax.semilogy(masses * 1000, rates, color=_PAL["s1"], linewidth=2.2,
                zorder=3)

    # Quark markers at the constituent masses that actually drive the
    # flavor weights (bare/current masses annotated for reference).
    from .particles import CONSTITUENT_MASSES
    quark_info = [
        # (name, mass, marker, bare-mass note, label anchor)
        # (name, mass, marker, label template, label anchor); {r} = flavor ratio
        ("u, d", CONSTITUENT_MASSES["u"], "o",
         "u, d — {m:.0f} MeV (bare 2-5 MeV)\nreference rate",
         dict(ha="right", va="bottom", ma="right", xytext=(-6, 13))),  # above-left
        ("s", CONSTITUENT_MASSES["s"], "D",
         "s — {m:.0f} MeV\n(bare 95 MeV)\ns/u = {r:.2f}",
         dict(ha="left", va="top", ma="left", xytext=(2, -34))),       # below
        ("c", CONSTITUENT_MASSES["c"], "^",
         "c — {m:.0f} MeV (bare 1270 MeV)\nc/u $\\approx$ {r:.0e}",
         dict(ha="right", va="center", ma="right", xytext=(-13, 2))),  # left
    ]
    # Ratios from the ACTUAL flavor weights (respects a configured
    # strangeness_suppression override); markers sit on the exponential.
    actual = producer.flavor_ratios()
    for name, mass_gev, marker, template, anchor in quark_info:
        mass_mev = mass_gev * 1000
        rate = producer.production_rate_vs_mass(np.array([mass_gev]))[0]
        ax.plot(mass_mev, rate, marker=marker, color=_PAL["ink"],
                markersize=7, linestyle="none", zorder=5, **_PT_KW)
        ratio = actual[name.split(",")[0]]
        ax.annotate(template.format(m=mass_mev, r=ratio),
                    xy=(mass_mev, rate), textcoords="offset points",
                    fontsize=9.5, color=_PAL["ink2"], zorder=6, **anchor)

    # Formula — bare mathtext annotation, no box
    kappa_gev2 = producer.kappa_gev2
    ax.text(0.97, 0.88,
            r"$P \;\sim\; \exp\!\left(-\dfrac{\pi\, m_q^{\,2}}{\kappa}\right)$",
            transform=ax.transAxes, fontsize=13, ha="right", va="top",
            color=_PAL["ink"])
    ax.text(0.97, 0.66,
            f"$\\kappa = {params.string_tension}$ GeV/fm"
            f" $= {kappa_gev2:.3f}$ GeV$^2$",
            transform=ax.transAxes, fontsize=10.5, ha="right", va="top",
            color=_PAL["ink2"])

    _style_ax(ax, r"Constituent quark mass (MeV/$c^2$)",
              "Relative production rate",
              "Schwinger mechanism: quark-antiquark pair production")
    ax.set_ylim(1e-19, 30)
    _finish(fig, f"Schwinger model - kappa = {kappa_gev2:.3f} GeV^2 "
                 "- constituent masses")
    _save(fig, output_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════
#  4.  Collision type comparison  (3-panel)
# ═══════════════════════════════════════════════════════════════════════

def plot_collision_comparison(results: dict[str, AnalysisResult],
                              output_path: Optional[Path] = None) -> Figure:
    """Compare spin correlations across collision systems.

    Panel 1: Short-range P for each system
    Panel 2: P vs Delta_R overlaid
    Panel 3: Lambda pT spectra
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    pair_type = "LLbar"

    # ── Panel 1: short-range P ──
    ax1 = axes[0]
    _zero_line(ax1)
    _ref_line(ax1, 0.181, "STAR 0.181", va="top")
    p_su6 = expected_correlation_su6()
    _ref_line(ax1, p_su6, f"SU(6) {p_su6:.3f}")

    ticks, tick_labels = [], []
    y_lo, y_hi = -0.06, 0.33
    for i, (ctype, result) in enumerate(results.items()):
        P, P_err = result.P_short.get(pair_type, (0, 1))
        ax1.errorbar(i, P, yerr=P_err, fmt=_MARKERS.get(ctype, "o"),
                     color=_COLORS.get(ctype, _PAL["s1"]), markersize=8,
                     linestyle="none", capsize=2.5, zorder=5, **_EB_KW)
        y_lo = min(y_lo, P - P_err - 0.02)
        y_hi = max(y_hi, P + P_err + 0.03)
        ticks.append(i)
        tick_labels.append(f"{_LABELS.get(ctype, ctype)}\n"
                           f"{result.sqrt_s:g} GeV")

    _style_ax(ax1, ylabel=r"$P_{\Lambda\bar{\Lambda}}$ (short-range)",
              title="Short-range correlation")
    ax1.set_xticks(ticks, tick_labels)
    ax1.tick_params(axis="x", length=0)
    ax1.set_xlim(-0.6, len(results) - 0.4)
    ax1.set_ylim(y_lo, y_hi)

    # ── Panel 2: P vs Delta_R (staggered x, no connecting lines) ──
    ax2 = axes[1]
    _zero_line(ax2)
    for i, (ctype, result) in enumerate(results.items()):
        if result.delta_r_bins is not None and pair_type in result.P_vs_delta_r:
            Pv, Pe = result.P_vs_delta_r[pair_type]
            dr = result.delta_r_bins
            bin_w = (dr[1] - dr[0]) if len(dr) > 1 else 0.5
            ok = Pe < 0.9  # drop empty-bin placeholders
            x = dr[ok] + (i - 1) * 0.07 * bin_w
            c = _COLORS.get(ctype, _PAL["s1"])
            ax2.errorbar(x, Pv[ok], yerr=Pe[ok], fmt=_MARKERS.get(ctype, "o"),
                         color=c, markersize=5.5, linestyle="none",
                         capsize=2.5, zorder=3, **_EB_KW,
                         label=_LABELS.get(ctype, ctype))

    _style_ax(ax2, r"$\Delta R$", r"$P_{\Lambda\bar{\Lambda}}$",
              "Correlation vs separation")
    ax2.set_ylim(-0.27, 0.45)
    ax2.legend(**_LEGEND_KW, loc="upper right")

    # ── Panel 3: pT spectra (unfilled steps, direct-labeled) ──
    ax3 = axes[2]
    label_y = 0.95
    for ctype, result in results.items():
        if len(result.lambda_pt) > 0:
            c = _COLORS.get(ctype, _PAL["s1"])
            ax3.hist(result.lambda_pt, bins=30, range=(0, 5),
                     histtype="step", color=c, linewidth=1.8, density=True)
            ax3.text(0.97, label_y,
                     f"{_LABELS.get(ctype, ctype)}  "
                     r"$\langle p_T\rangle$"
                     f" = {result.lambda_pt.mean():.2f}",
                     transform=ax3.transAxes, ha="right", va="top",
                     fontsize=9.5, color=c)
            label_y -= 0.075

    _style_ax(ax3, r"$p_T$ (GeV/$c$)", "Normalized",
              r"$\Lambda$ transverse momentum")
    ax3.set_yscale("log")

    fig.suptitle("Vacuum probe — collision-system comparison")
    note = " - ".join(
        f"{_STAMP_NAMES.get(ct, ct)} {r.n_events:,} ev"
        for ct, r in results.items())
    _finish(fig, note, top=0.92)
    _save(fig, output_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════
#  5.  Lambda kinematics
# ═══════════════════════════════════════════════════════════════════════

def plot_particle_kinematics(result: AnalysisResult,
                             output_path: Optional[Path] = None,
                             cuts: Optional[AnalysisCuts] = None) -> Figure:
    """Lambda kinematic distributions with the acceptance cuts shown.

    `cuts` should be the AnalysisCuts the analysis actually used
    (config.cuts); defaults to the STAR-like AnalysisCuts() values.
    """
    if cuts is None:
        cuts = AnalysisCuts()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    cuts_pt = (cuts.pt_min, cuts.pt_max)
    cuts_y = cuts.rapidity_max
    c_sys = _COLORS.get(result.collision_type, _PAL["s1"])
    span_kw = dict(color=_PAL["muted"], alpha=0.10, linewidth=0, zorder=0)

    def _mean_line(ax, value, text):
        ax.axvline(value, color=_PAL["ink2"], linestyle=(0, (4, 4)),
                   linewidth=1.2, zorder=4)
        ax.annotate(text, xy=(value, 0.97),
                    xycoords=("data", "axes fraction"),
                    xytext=(5, 0), textcoords="offset points",
                    ha="left", va="top", fontsize=9.5, color=_PAL["ink2"])

    # ── pT ──
    ax = axes[0]
    if len(result.lambda_pt) > 0:
        _hist_fill(ax, result.lambda_pt, bins=50, range=(0, 6), color=c_sys)
        _mean_line(ax, result.lambda_pt.mean(),
                   r"$\langle p_T\rangle$" +
                   f" = {result.lambda_pt.mean():.2f}")
        # Acceptance: light shading outside the cuts
        ax.axvspan(0, cuts_pt[0], **span_kw)
        ax.axvspan(cuts_pt[1], 6, **span_kw)
        ax.annotate("outside\nacceptance",
                    xy=((cuts_pt[1] + 6) / 2, 0.40),
                    xycoords=("data", "axes fraction"),
                    ha="center", va="center", fontsize=8.5,
                    color=_PAL["muted"], rotation=90)
        in_cut = np.sum((result.lambda_pt >= cuts_pt[0]) &
                        (result.lambda_pt <= cuts_pt[1]))
        frac = in_cut / len(result.lambda_pt)
        ax.annotate(f"in acceptance: {frac:.0%}",
                    xy=(0.97, 0.86), xycoords="axes fraction",
                    ha="right", va="top", fontsize=9.5, color=_PAL["ink2"])
    _style_ax(ax, r"$p_T$ (GeV/$c$)", "Counts",
              r"$\Lambda$ transverse momentum")

    # ── Rapidity ──
    ax = axes[1]
    if len(result.lambda_rapidity) > 0:
        _hist_fill(ax, result.lambda_rapidity, bins=50, range=(-3, 3),
                   color=c_sys)
        ax.axvspan(-3, -cuts_y, **span_kw)
        ax.axvspan(cuts_y, 3, **span_kw)
        in_cut = np.sum(np.abs(result.lambda_rapidity) <= cuts_y)
        frac = in_cut / len(result.lambda_rapidity)
        ax.annotate(f"$|y| < {cuts_y:g}$: {frac:.0%}",
                    xy=(0.97, 0.96), xycoords="axes fraction",
                    ha="right", va="top", fontsize=9.5, color=_PAL["ink2"])
    _style_ax(ax, "Rapidity $y$", "Counts", r"$\Lambda$ rapidity")

    # ── Multiplicity ──
    ax = axes[2]
    if len(result.multiplicity) > 0:
        # Integer-aligned bins avoid aliasing combs on the discrete counts
        mmax = float(result.multiplicity.max())
        m_bins = np.arange(-0.5, mmax + 1.5) if mmax <= 80 else 50
        _hist_fill(ax, result.multiplicity, bins=m_bins, color=c_sys)
        _mean_line(ax, result.multiplicity.mean(),
                   f"mean = {result.multiplicity.mean():.1f}")
    _style_ax(ax, "Multiplicity", "Events", "Event multiplicity")

    fig.suptitle(
        r"$\Lambda$ kinematics — "
        f"{_LABELS.get(result.collision_type, result.collision_type)} at "
        r"$\sqrt{s}$" + f" = {result.sqrt_s:g} GeV")
    _finish(fig, _stamp(result), top=0.92)
    _save(fig, output_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════
#  6.  NEW — Lund fragmentation function
# ═══════════════════════════════════════════════════════════════════════

def plot_lund_fragmentation(lund_params: Optional[LundParams] = None,
                            output_path: Optional[Path] = None) -> Figure:
    """Symmetric Lund fragmentation function f(z) for several m_perp values.

    f(z) = (1/z) (1-z)^a  exp(-b m_perp^2 / z)

    Controls how the string's energy is shared among produced hadrons.
    Low-z = soft hadron; high-z = hard hadron carrying most of the
    available light-cone momentum.
    """
    if lund_params is None:
        lund_params = LundParams()

    a, b = lund_params.a, lund_params.b
    fig, ax = plt.subplots(figsize=(8, 5.4))

    z = np.linspace(0.02, 0.98, 400)
    # The docs-site chart: one curve per hadron transverse mass
    curves = [
        (r"$\pi$", 0.1396, _PAL["s1"], dict(ha="left", xytext=(10, -2))),
        ("$K$", 0.4937, _PAL["s2"], dict(ha="left", xytext=(6, 8))),
        (r"$\Lambda$", 1.1157, _PAL["s3"], dict(ha="left", xytext=(6, 8))),
    ]
    for label, m_perp, color, anchor in curves:
        fz = (1 / z) * (1 - z) ** a * np.exp(-b * m_perp ** 2 / z)
        fz /= np.trapezoid(fz, z)  # normalize
        ax.plot(z, fz, color=color, linewidth=2.2)
        i_pk = int(np.argmax(fz))
        ax.annotate(f"{label}  ($m_\\perp = {m_perp:.2f}$ GeV)",
                    xy=(z[i_pk], fz[i_pk]), textcoords="offset points",
                    va="bottom", fontsize=10, color=color, **anchor)

    # Formula — bare mathtext, no box
    ax.text(0.97, 0.92,
            r"$f(z) = \dfrac{1}{z}\,(1-z)^{\,a}\;"
            r"\exp\!\left(-\dfrac{b\,m_\perp^{\,2}}{z}\right)$",
            transform=ax.transAxes, fontsize=13, va="top", ha="right",
            color=_PAL["ink"])
    ax.text(0.97, 0.66, f"$a = {a},\\;\\; b = {b}$ GeV$^{{-2}}$",
            transform=ax.transAxes, fontsize=10.5, va="top", ha="right",
            color=_PAL["ink2"])

    _style_ax(ax, "Light-cone momentum fraction $z$",
              "$f(z)$  (normalized)",
              "Lund symmetric fragmentation function")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    _finish(fig, f"Lund a = {a}, b = {b} GeV^-2 - m_perp of pi / K / Lambda")
    _save(fig, output_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════
#  7.  NEW — Spin decoherence model
# ═══════════════════════════════════════════════════════════════════════

def plot_spin_decoherence_model(spin_params: Optional[SpinParams] = None,
                                result: Optional[AnalysisResult] = None,
                                output_path: Optional[Path] = None) -> Figure:
    """The decoherence model that the generator actually applies.

    Same-origin pairs are produced with intrinsic correlation
        P(DR) = (1/3) * E[f1 f2] * exp(-DR^2 / 2 sigma^2)
    where E[f1 f2] = ((1 - f_fd) + f_fd * depol)^2 is the feed-down
    dilution. The inclusive measurement is further diluted by the
    combinatorial signal fraction f_sig(DR); when a simulation result is
    supplied, the full model prediction P_intrinsic(DR) * f_sig(DR) is
    drawn against the measured points — a closure comparison.
    """
    if spin_params is None:
        spin_params = SpinParams()

    fig, ax = plt.subplots(figsize=(8, 5.4))

    dr = np.linspace(0, 4, 300)
    scale = spin_params.decoherence_scale
    f_fd = spin_params.feeddown_fraction
    depol = spin_params.sigma0_depolarization
    f_eff2 = ((1 - f_fd) + f_fd * depol) ** 2

    _zero_line(ax)

    decoh = np.exp(-dr ** 2 / (2 * scale ** 2))
    ax.plot(dr, (1 / 3) * decoh, color=_PAL["muted"], linestyle=":",
            linewidth=1.4, zorder=2,
            label=(r"$\frac{1}{3}\,D(\Delta R)$, $\sigma = "
                   f"{scale:.2f}$ (no feed-down)"))
    ax.plot(dr, (1 / 3) * f_eff2 * decoh, color=_PAL["s1"], linewidth=2.2,
            zorder=3,
            label=(r"intrinsic: $\frac{1}{3}\,E[f_1 f_2]\,D(\Delta R)$"
                   f", $E[f_1f_2] = {f_eff2:.2f}$"))

    # Overlay the full model (x signal fraction) and simulation points
    if result is not None and result.delta_r_bins is not None:
        pt = "LLbar"
        if pt in result.signal_fraction_vs_dr:
            dr_c, f_sig = result.signal_fraction_vs_dr[pt]
            model = ((1 / 3) * f_eff2
                     * np.exp(-dr_c ** 2 / (2 * scale ** 2)) * f_sig)
            ax.plot(dr_c, model, color=_PAL["s2"], linestyle=(0, (5, 3)),
                    linewidth=1.8, marker="s", markersize=4, zorder=4,
                    label=r"model $\times\,f_{\rm sig}(\Delta R)$ (inclusive)")
        if pt in result.P_vs_delta_r:
            Pv, Pe = result.P_vs_delta_r[pt]
            ax.errorbar(result.delta_r_bins, Pv, yerr=Pe, fmt="o",
                        color=_PAL["ink"], markersize=6, linestyle="none",
                        capsize=2.5, zorder=5, **_EB_KW,
                        label="simulation (inclusive)")

        # STAR short-range measurement (inclusive, like the model curve)
        ax.errorbar([0.3], [0.181], yerr=[0.041], fmt="D",
                    color=_PAL["star"], markersize=7.5, capsize=2.5,
                    zorder=6, **_EB_KW)
        ax.annotate("STAR", xy=(0.3, 0.181), xytext=(9, 10),
                    textcoords="offset points", fontsize=9.5,
                    color=_PAL["star"])

    _style_ax(ax, r"$\Delta R = \sqrt{\Delta y^2 + \Delta\phi^2}$",
              r"$P_{\Lambda_1\Lambda_2}(\Delta R)$",
              "Quantum decoherence of spin correlations")
    ax.set_xlim(0, 4)
    ax.set_ylim(-0.05, 0.40)
    ax.legend(**_LEGEND_KW, loc="upper right")

    note = f"sigma = {scale:.2f} - f_fd = {f_fd:.0%}"
    if result is not None:
        note = _stamp(result) + " - " + note
    _finish(fig, note)
    _save(fig, output_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════
#  8.  NEW — Feed-down depolarization
# ═══════════════════════════════════════════════════════════════════════

def plot_feeddown_diagram(spin_params: Optional[SpinParams] = None,
                          output_path: Optional[Path] = None) -> Figure:
    """Visualize how Sigma0 feed-down dilutes the spin correlation signal.

    Left: composition of reconstructed Lambda sample
    Right: intrinsic same-origin pair correlation vs feed-down fraction.
    This is the correlation BEFORE combinatorial dilution; the measured
    short-range P carries a further factor of the signal fraction f_sig,
    so the STAR point is shown as an annotated reference, not a direct
    comparison to the curve.
    """
    if spin_params is None:
        spin_params = SpinParams()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5))

    f_fd = spin_params.feeddown_fraction
    depol = spin_params.sigma0_depolarization

    # ── Left: bar chart of Lambda sources ──
    categories = ["Primary\n$\\Lambda$",
                  "$\\Sigma^0 \\to \\Lambda\\gamma$\n(feed-down)"]
    fractions = [1 - f_fd, f_fd]
    pol_transfer = [1.0, depol]

    ax1.bar(categories, fractions, width=0.55, color=_PAL["s1"],
            alpha=0.35, linewidth=0, zorder=2)
    ax1.bar(categories, fractions, width=0.55, fill=False,
            edgecolor=_PAL["s1"], linewidth=1.5, zorder=3)
    for x, (frac, pt) in enumerate(zip(fractions, pol_transfer)):
        ax1.annotate(f"{frac:.0%}", xy=(x, frac), xytext=(0, 16),
                     textcoords="offset points", ha="center",
                     fontsize=12, color=_PAL["ink"], fontweight="semibold")
        ax1.annotate(f"pol. transfer {pt:.2f}", xy=(x, frac), xytext=(0, 4),
                     textcoords="offset points", ha="center",
                     fontsize=9, color=_PAL["ink2"])

    _style_ax(ax1, ylabel="Fraction of reconstructed $\\Lambda$",
              title="$\\Lambda$ sample composition", grid=False)
    ax1.set_ylim(0, 1.12)
    ax1.tick_params(axis="x", length=0)

    # ── Right: intrinsic pair correlation vs feed-down fraction ──
    f_range = np.linspace(0, 1, 200)
    f_eff = (1 - f_range) + f_range * depol
    P_pair = f_eff ** 2 * (1.0 / 3.0)

    # STAR and SU(6) reference. The STAR point is a MEASURED short-range P:
    # it additionally carries the combinatorial signal fraction,
    # P_meas ~ P_intr x f_sig, so it sits below the intrinsic curve.
    _ref_line(ax2, 1 / 3, "no feed-down limit ($P = 1/3$)")
    _ref_line(ax2, 0.181, r"STAR 0.181 ($\approx P_{\rm intr}"
                          r"\times f_{\rm sig}$)", va="top")

    ax2.plot(f_range * 100, P_pair, color=_PAL["s1"], linewidth=2.2,
             zorder=3)
    ax2.annotate("intrinsic same-origin $P$\n(before combinatorial dilution)",
                 xy=(10, ((1 - 0.10) + 0.10 * depol) ** 2 / 3),
                 xytext=(12, 8), textcoords="offset points",
                 fontsize=10, color=_PAL["s1"])

    # Marked working points: this simulation's default, and the high
    # inclusive feed-down figure sometimes quoted.
    for f_pt, name, anchor in [
        (f_fd, f"default $f$ = {f_fd:.0%}",
         dict(ha="left", va="bottom", xytext=(8, 6))),
        (0.89, "inclusive quote $f$ = 89%",
         dict(ha="right", va="bottom", xytext=(-2, 10))),
    ]:
        P_at = ((1 - f_pt) + f_pt * depol) ** 2 / 3
        ax2.plot(f_pt * 100, P_at, "o", color=_PAL["ink"], markersize=6,
                 zorder=5, **_PT_KW)
        ax2.annotate(f"{name}\n$P_{{\\rm intr}} = {P_at:.3f}$",
                     xy=(f_pt * 100, P_at), textcoords="offset points",
                     fontsize=9.5, color=_PAL["ink2"], **anchor)

    _style_ax(ax2, "Feed-down fraction (%)",
              r"Intrinsic $P_{\Lambda\bar{\Lambda}}$",
              "Signal dilution from $\\Sigma^0$ feed-down")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 0.40)

    fig.suptitle("Feed-down depolarization")
    _finish(fig, f"f_fd = {f_fd:.0%} - Sigma0 spin transfer = "
                 f"{depol:.3f} (1/9)", top=0.92)
    _save(fig, output_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════
#  9.  NEW — Signal extraction (MC truth)
# ═══════════════════════════════════════════════════════════════════════

def plot_signal_extraction(result: AnalysisResult,
                           output_path: Optional[Path] = None) -> Figure:
    """Decompose the cos(theta*) distribution into signal + background.

    Left: overlaid cos(theta*) for same-origin vs combinatorial pairs
    Right: signal fraction vs Delta_R  (short-range is enriched)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    pair_type = "LLbar"

    # ── Left: signal vs background cos(theta*) ──
    sig_data = result.cos_theta_short.get(f"{pair_type}_signal", np.array([]))
    bkg_data = result.cos_theta_short.get(f"{pair_type}_background",
                                          np.array([]))
    all_data = result.cos_theta_short.get(pair_type, np.array([]))

    if len(all_data) > 20:
        bins = np.linspace(-1, 1, 21)
        _zero_line(ax1, 0.5)
        ax1.hist(all_data, bins=bins, histtype="step", color=_PAL["ink"],
                 linewidth=1.2, density=True, zorder=4,
                 label=f"all pairs ({len(all_data):,})")

        if len(sig_data) > 5:
            _hist_fill(ax1, sig_data, bins=bins, color=_PAL["s3"],
                       density=True,
                       label=f"same-origin ({len(sig_data):,})")
        if len(bkg_data) > 5:
            ax1.hist(bkg_data, bins=bins, histtype="step", color=_PAL["s2"],
                     linewidth=1.8, linestyle=(0, (5, 3)), density=True,
                     zorder=5, label=f"combinatorial ({len(bkg_data):,})")

        P_all, _ = result.P_short.get(pair_type, (0, 1))
        f_sig = result.signal_fraction_short.get(pair_type, 0)
        ax1.annotate(f"signal fraction {f_sig:.1%}\n"
                     f"$P_{{\\rm all}} = {P_all:.3f}$",
                     xy=(0.03, 0.96), xycoords="axes fraction",
                     va="top", fontsize=10.5, color=_PAL["ink"])
        # Headroom above the tallest step so noisy bins never clip and the
        # legend keeps clear of the histograms.
        dens_max = 0.55
        for arr in (all_data, sig_data, bkg_data):
            if len(arr) > 5:
                d, _ = np.histogram(arr, bins=bins, density=True)
                dens_max = max(dens_max, float(d.max()))
        ax1.set_ylim(0, dens_max * 1.30)
        ax1.legend(**_LEGEND_KW, loc="upper right")
    else:
        _no_data(ax1, "Insufficient data")

    _style_ax(ax1, r"$\cos\theta^*$", "Normalized",
              r"$\Lambda\bar{\Lambda}$ pair decomposition (short-range)")
    ax1.set_xlim(-1, 1)

    # ── Right: signal fraction vs Delta_R ──
    sig_frac_dr = result.signal_fraction_vs_dr.get(pair_type)
    if sig_frac_dr is not None and len(sig_frac_dr[0]) > 0:
        dr_c, f_vals = sig_frac_dr
        ax2.fill_between(dr_c, 0, f_vals * 100, color=_PAL["s1"],
                         alpha=0.12, linewidth=0, zorder=2)
        ax2.plot(dr_c, f_vals * 100, color=_PAL["s1"], linewidth=2.2,
                 marker="o", markersize=5, zorder=3, **_PT_KW)
        avg = result.signal_fraction_short.get(pair_type, 0)
        _ref_line(ax2, avg * 100, f"short-range avg {avg:.1%}")
        ax2.set_ylim(0, 105)
    else:
        _no_data(ax2, "No per-bin data")

    _style_ax(ax2, r"$\Delta R$", "Signal fraction (%)",
              "Same-origin pair enrichment")
    ax2.set_xlim(0, 3.5)

    fig.suptitle("Signal extraction — Monte Carlo truth")
    _finish(fig, _stamp(result), top=0.92)
    _save(fig, output_path)
    return fig
