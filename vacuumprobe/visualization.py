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
from .config import SchwingerParams, LundParams, SpinParams

# ── Global style constants ──────────────────────────────────────────────
_FONT = dict(label=13, tick=11, legend=10, title=14, suptitle=15)
_LEGEND_KW = dict(fontsize=_FONT["legend"], framealpha=0.92, edgecolor="0.75")
_GRID_KW = dict(alpha=0.20, linestyle=":", linewidth=0.6)
_DPI = 150
_COLORS = {
    "pp": "#1f77b4",       # blue
    "heavy_ion": "#d62728", # red
    "ee": "#2ca02c",        # green
}
_MARKERS = {"pp": "s", "heavy_ion": "D", "ee": "^"}
_LABELS = {"pp": "p+p", "heavy_ion": "Au+Au", "ee": r"$e^+e^-$"}


def _style_ax(ax, xlabel=None, ylabel=None, title=None, grid=True):
    """Apply consistent styling to an axes."""
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=_FONT["label"])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=_FONT["label"])
    if title:
        ax.set_title(title, fontsize=_FONT["title"])
    ax.tick_params(labelsize=_FONT["tick"])
    if grid:
        ax.grid(**_GRID_KW)


def _save(fig, path):
    if path:
        fig.savefig(path, dpi=_DPI, bbox_inches="tight")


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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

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

        if len(data) < 10:
            ax.text(0.5, 0.5, "Insufficient statistics",
                    transform=ax.transAxes, ha="center", fontsize=12,
                    color="0.4")
            _style_ax(ax, r"$\cos\theta^*$",
                      r"$(1/N)\;dN/d\cos\theta^*$",
                      f"{label} {tex}")
            continue

        centers, density, errors = angular_distribution_histogram(data)
        ax.errorbar(centers, density, yerr=errors, fmt="ko", markersize=4,
                    capsize=2, zorder=3, label="Simulation")

        P, P_err = getattr(result, p_key).get(pair_type, (0, 1))
        x_fit = np.linspace(-1, 1, 200)
        y_fit = 0.5 * (1.0 + alpha_prod * P * x_fit)

        # Fit line + uncertainty band
        y_hi = 0.5 * (1.0 + alpha_prod * (P + P_err) * x_fit)
        y_lo = 0.5 * (1.0 + alpha_prod * (P - P_err) * x_fit)
        ax.fill_between(x_fit, y_lo, y_hi, color="red", alpha=0.12, zorder=1)
        ax.plot(x_fit, y_fit, "r-", linewidth=2, zorder=2,
                label=f"Fit: $P = {P:.3f} \\pm {P_err:.3f}$")

        # Reference lines
        ax.axhline(0.5, color="0.55", ls="--", lw=0.8, label="$P = 0$ (flat)")

        # P = 1/3 reference for short-range
        if "Short" in label:
            y_third = 0.5 * (1.0 + alpha_prod * (1 / 3) * x_fit)
            ax.plot(x_fit, y_third, color="royalblue", ls=":", lw=1.2,
                    alpha=0.6, label="$P = 1/3$ (full corr.)")

        _style_ax(ax, r"$\cos\theta^*$",
                  r"$(1/N)\;dN/d\cos\theta^*$",
                  f"{label} {tex}  ({n_pairs:,} pairs)")
        ax.set_xlim(-1, 1)
        ax.legend(**_LEGEND_KW, loc="upper right" if alpha_prod * P < 0
                  else "upper left")

    fig.suptitle(
        f"Angular distribution — {result.collision_type} at "
        r"$\sqrt{s}$" + f" = {result.sqrt_s} GeV",
        fontsize=_FONT["suptitle"], fontweight="bold",
    )
    fig.tight_layout()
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
    fig, ax = plt.subplots(figsize=(8, 6))

    pair_type = "LLbar"
    has_data = (result.delta_r_bins is not None and
                pair_type in result.P_vs_delta_r)

    if has_data:
        dr = result.delta_r_bins
        P_vals, P_errs = result.P_vs_delta_r[pair_type]

        ax.errorbar(dr, P_vals, yerr=P_errs, fmt="ko", markersize=7,
                    capsize=4, capthick=1.3, zorder=4,
                    label=r"$\Lambda\bar{\Lambda}$ (signal channel)")

        # Same-sign control channels: purely combinatorial, expected flat 0
        controls = [("LL", "s", r"$\Lambda\Lambda$ control"),
                    ("LbarLbar", "^", r"$\bar{\Lambda}\bar{\Lambda}$ control")]
        for ctrl, marker, lab in controls:
            if ctrl in result.P_vs_delta_r:
                Pc, Ec = result.P_vs_delta_r[ctrl]
                ax.errorbar(dr, Pc, yerr=Ec, fmt=marker, markersize=6,
                            markerfacecolor="none", color="0.45",
                            capsize=3, zorder=3, label=lab)

        # Decoherence fit: P(DR) = P0 * exp(-DR^2 / (2*s^2))
        from scipy.optimize import curve_fit

        def _gauss(x, P0, s):
            return P0 * np.exp(-x**2 / (2 * s**2))

        try:
            mask = P_errs < 5  # exclude nonsense bins
            popt, _ = curve_fit(_gauss, dr[mask], P_vals[mask],
                                p0=[0.2, 1.0], sigma=P_errs[mask],
                                absolute_sigma=True, maxfev=5000)
            x_smooth = np.linspace(0, 3.5, 200)
            y_smooth = _gauss(x_smooth, *popt)
            ax.plot(x_smooth, y_smooth, "k--", lw=1.5, alpha=0.7,
                    label=(f"Decoherence fit\n"
                           f"$P_0={popt[0]:.2f},\\;"
                           f"\\sigma={popt[1]:.2f}$"))
        except (RuntimeError, ValueError):
            pass

        # Reference lines
        ax.axhline(0, color="0.55", ls="--", lw=0.8)
        ax.axhline(1 / 3, color="royalblue", ls=":", lw=1.2, alpha=0.6,
                    label=r"$P = 1/3$ (fully aligned)")
        p_su6 = expected_correlation_su6()
        ax.axhline(p_su6, color="seagreen", ls=":", lw=1.2, alpha=0.6,
                    label=f"SU(6) model ({p_su6:.3f})")

        # STAR data point
        ax.errorbar([0.3], [0.181], yerr=[0.041], fmt="rs", markersize=9,
                    capsize=5, capthick=1.5, zorder=5,
                    label="STAR data (short-range)")
    else:
        ax.text(0.5, 0.5, "Insufficient $\\Delta R$ data",
                transform=ax.transAxes, ha="center", fontsize=12, color="0.4")

    _style_ax(ax, r"$\Delta R = \sqrt{\Delta y^2 + \Delta\phi^2}$",
              r"$P_{\Lambda_1\Lambda_2}$",
              f"Spin correlation vs pair separation\n"
              f"{result.collision_type} at "
              r"$\sqrt{s}$" + f" = {result.sqrt_s} GeV")
    ax.set_xlim(0, 3.5)
    ax.legend(**_LEGEND_KW)
    fig.tight_layout()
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

    fig, ax = plt.subplots(figsize=(9, 6))

    masses = np.linspace(0, 1.8, 400)
    rng = np.random.default_rng(0)
    producer = SchwingerProducer(params, rng)
    rates = producer.production_rate_vs_mass(masses)

    ax.semilogy(masses * 1000, rates, color="#1f77b4", linewidth=2.5)

    # Quark markers at the constituent masses that actually drive the
    # flavor weights (bare/current masses annotated for reference).
    from .particles import CONSTITUENT_MASSES
    quark_info = [
        ("u, d", CONSTITUENT_MASSES["u"], "#e41a1c", "o", "bare 2-5 MeV"),
        ("s", CONSTITUENT_MASSES["s"], "#984ea3", "D", "bare 95 MeV"),
        ("c", CONSTITUENT_MASSES["c"], "#ff7f00", "^", "bare 1270 MeV"),
    ]
    # Ratios from the ACTUAL flavor weights (respects a configured
    # strangeness_suppression override); markers sit on the exponential.
    actual = producer.flavor_ratios()
    for name, mass_gev, color, marker, bare in quark_info:
        mass_mev = mass_gev * 1000
        rate = producer.production_rate_vs_mass(np.array([mass_gev]))[0]
        ax.plot(mass_mev, rate, marker=marker, color=color, markersize=11,
                markeredgecolor="k", markeredgewidth=0.8, zorder=5)
        ratio = actual[name.split(",")[0]]
        ratio_txt = (f"{name}/u = {ratio:.2f}" if ratio > 1e-3
                     else f"{name}/u $\\approx$ {ratio:.0e}")
        ax.annotate(f"  {name}  ({mass_mev:.0f} MeV, {bare})\n  {ratio_txt}",
                    (mass_mev, rate), fontsize=10, fontweight="bold",
                    color=color, va="bottom")
        ax.axvline(mass_mev, color=color, ls=":", lw=0.7, alpha=0.4)

    # Formula inset box
    kappa_gev2 = producer.kappa_gev2
    box_text = (r"$P \;\sim\; \exp\!\left(-\frac{\pi\, m_q^{\,2}}{\kappa}\right)$"
                "\n\n"
                f"$\\kappa = {params.string_tension}$ GeV/fm"
                f" $= {kappa_gev2:.3f}$ GeV$^2$")
    props = dict(boxstyle="round,pad=0.6", facecolor="white",
                 edgecolor="0.7", alpha=0.95)
    ax.text(0.5, 0.35, box_text, transform=ax.transAxes, fontsize=13,
            va="top", ha="center", bbox=props)

    _style_ax(ax, r"Constituent quark mass (MeV/$c^2$)",
              "Relative production rate",
              "Schwinger mechanism: quark-antiquark pair production")
    ax.set_ylim(bottom=1e-19)
    fig.tight_layout()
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
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    pair_type = "LLbar"

    # ── Panel 1: short-range P ──
    ax1 = axes[0]
    x_pos = 0
    for ctype, result in results.items():
        P, P_err = result.P_short.get(pair_type, (0, 1))
        c = _COLORS.get(ctype, "0.3")
        m = _MARKERS.get(ctype, "o")
        lab = _LABELS.get(ctype, ctype)
        ax1.errorbar(x_pos, P, yerr=P_err, fmt=m, color=c,
                     markersize=10, capsize=6, capthick=1.3,
                     label=f"{lab} ($\\sqrt{{s}}$={result.sqrt_s})")
        x_pos += 1

    ax1.axhline(0, color="0.55", ls="--", lw=0.8)
    ax1.axhline(0.181, color="orange", ls=":", lw=1.4,
                label="STAR (0.181)")
    p_su6 = expected_correlation_su6()
    ax1.axhline(p_su6, color="purple", ls=":", lw=1.4,
                label=f"SU(6) ({p_su6:.3f})")
    _style_ax(ax1, ylabel=r"$P_{\Lambda\bar{\Lambda}}$ (short-range)",
              title="Short-range spin correlation")
    ax1.set_xticks([])
    ax1.legend(fontsize=9, framealpha=0.92, edgecolor="0.75")

    # ── Panel 2: P vs Delta_R ──
    ax2 = axes[1]
    for ctype, result in results.items():
        if result.delta_r_bins is not None and pair_type in result.P_vs_delta_r:
            Pv, Pe = result.P_vs_delta_r[pair_type]
            c = _COLORS.get(ctype, "0.3")
            m = _MARKERS.get(ctype, "o")
            lab = _LABELS.get(ctype, ctype)
            ax2.errorbar(result.delta_r_bins, Pv, yerr=Pe,
                         fmt=f"{m}-", color=c, markersize=6, capsize=3,
                         lw=1.2, label=lab)

    ax2.axhline(0, color="0.55", ls="--", lw=0.8)
    _style_ax(ax2, r"$\Delta R$", r"$P_{\Lambda\bar{\Lambda}}$",
              "Correlation vs separation")
    ax2.legend(**_LEGEND_KW)

    # ── Panel 3: pT spectra ──
    ax3 = axes[2]
    for ctype, result in results.items():
        if len(result.lambda_pt) > 0:
            c = _COLORS.get(ctype, "0.3")
            lab = _LABELS.get(ctype, ctype)
            mean_pt = result.lambda_pt.mean()
            ax3.hist(result.lambda_pt, bins=30, range=(0, 5),
                     histtype="step", color=c, linewidth=2,
                     density=True, label=f"{lab}  "
                     + r"$\langle p_T\rangle$"
                     + f"={mean_pt:.2f}")

    _style_ax(ax3, r"$p_T$ (GeV/$c$)", "Normalized",
              r"$\Lambda$ transverse momentum")
    ax3.set_yscale("log")
    ax3.legend(**_LEGEND_KW)

    fig.suptitle("Vacuum probe: collision-type comparison",
                 fontsize=_FONT["suptitle"], fontweight="bold")
    fig.tight_layout()
    _save(fig, output_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════
#  5.  Lambda kinematics
# ═══════════════════════════════════════════════════════════════════════

def plot_particle_kinematics(result: AnalysisResult,
                             output_path: Optional[Path] = None) -> Figure:
    """Lambda kinematic distributions with STAR acceptance cuts shown."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    cuts_pt = (0.5, 5.0)
    cuts_y = 1.0

    # ── pT ──
    ax = axes[0]
    if len(result.lambda_pt) > 0:
        ax.hist(result.lambda_pt, bins=50, range=(0, 6),
                color="steelblue", alpha=0.7, edgecolor="white", lw=0.4)
        ax.axvline(result.lambda_pt.mean(), color="red", ls="--", lw=1.3,
                   label=fr"$\langle p_T\rangle = {result.lambda_pt.mean():.2f}$ GeV/$c$")
        # Cut boundaries
        ax.axvspan(0, cuts_pt[0], color="gray", alpha=0.12)
        ax.axvspan(cuts_pt[1], 6, color="gray", alpha=0.12)
        in_cut = np.sum((result.lambda_pt >= cuts_pt[0]) &
                        (result.lambda_pt <= cuts_pt[1]))
        frac = in_cut / len(result.lambda_pt)
        ax.text(0.97, 0.95, f"Acceptance: {frac:.0%}",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=10, color="0.3")
    _style_ax(ax, r"$p_T$ (GeV/$c$)", "Counts",
              r"$\Lambda$ transverse momentum")
    ax.legend(**_LEGEND_KW)

    # ── Rapidity ──
    ax = axes[1]
    if len(result.lambda_rapidity) > 0:
        ax.hist(result.lambda_rapidity, bins=50, range=(-3, 3),
                color="coral", alpha=0.7, edgecolor="white", lw=0.4)
        ax.axvspan(-3, -cuts_y, color="gray", alpha=0.12)
        ax.axvspan(cuts_y, 3, color="gray", alpha=0.12)
        in_cut = np.sum(np.abs(result.lambda_rapidity) <= cuts_y)
        frac = in_cut / len(result.lambda_rapidity)
        ax.text(0.97, 0.95, f"|y| < {cuts_y}: {frac:.0%}",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=10, color="0.3")
    _style_ax(ax, "Rapidity $y$", "Counts", r"$\Lambda$ rapidity")

    # ── Multiplicity ──
    ax = axes[2]
    if len(result.multiplicity) > 0:
        ax.hist(result.multiplicity, bins=50,
                color="mediumseagreen", alpha=0.7, edgecolor="white", lw=0.4)
        ax.axvline(result.multiplicity.mean(), color="red", ls="--", lw=1.3,
                   label=f"Mean = {result.multiplicity.mean():.1f}")
    _style_ax(ax, "Multiplicity", "Events", "Event multiplicity")
    ax.legend(**_LEGEND_KW)

    fig.suptitle(
        f"{result.collision_type} at "
        r"$\sqrt{s}$" + f" = {result.sqrt_s} GeV",
        fontsize=_FONT["suptitle"], fontweight="bold",
    )
    fig.tight_layout()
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
    fig, ax = plt.subplots(figsize=(8, 5.5))

    z = np.linspace(0.02, 0.98, 400)
    m_perps = [0.3, 0.5, 1.0, 1.5, 2.0]
    cmap = plt.cm.viridis_r
    colors = [cmap(i / (len(m_perps) - 1)) for i in range(len(m_perps))]

    for m_perp, color in zip(m_perps, colors):
        fz = (1 / z) * (1 - z) ** a * np.exp(-b * m_perp ** 2 / z)
        fz /= np.trapezoid(fz, z)  # normalize
        ax.plot(z, fz, color=color, lw=2.2,
                label=f"$m_\\perp = {m_perp}$ GeV")

    # Formula box
    box_text = (r"$f(z) = \frac{1}{z}\,(1-z)^{\,a}\;"
                r"\exp\!\left(-\frac{b\,m_\perp^{\,2}}{z}\right)$"
                f"\n$a = {a},\\;\\; b = {b}$ GeV$^{{-2}}$")
    props = dict(boxstyle="round,pad=0.5", facecolor="white",
                 edgecolor="0.7", alpha=0.95)
    ax.text(0.97, 0.97, box_text, transform=ax.transAxes, fontsize=12,
            va="top", ha="right", bbox=props)

    _style_ax(ax, "Light-cone momentum fraction $z$",
              "$f(z)$  (normalized)",
              "Lund symmetric fragmentation function")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.legend(**_LEGEND_KW, title=r"Transverse mass $m_\perp$",
              title_fontsize=10)
    fig.tight_layout()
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

    fig, ax = plt.subplots(figsize=(8, 5.5))

    dr = np.linspace(0, 4, 300)
    scale = spin_params.decoherence_scale
    f_fd = spin_params.feeddown_fraction
    depol = spin_params.sigma0_depolarization
    f_eff2 = ((1 - f_fd) + f_fd * depol) ** 2

    decoh = np.exp(-dr ** 2 / (2 * scale ** 2))
    ax.plot(dr, (1 / 3) * decoh, color="royalblue", ls=":", lw=2,
            label=r"$\frac{1}{3}\,D(\Delta R)$ (no feed-down)")
    ax.plot(dr, (1 / 3) * f_eff2 * decoh, color="darkorange", ls="-", lw=2,
            label=(r"$\frac{1}{3}\,E[f_1 f_2]\,D(\Delta R)$"
                   f"  (intrinsic, $E[f_1f_2]$={f_eff2:.2f})"))

    # Overlay the full model (x signal fraction) and simulation points
    if result is not None and result.delta_r_bins is not None:
        pt = "LLbar"
        if pt in result.signal_fraction_vs_dr:
            dr_c, f_sig = result.signal_fraction_vs_dr[pt]
            model = ((1 / 3) * f_eff2
                     * np.exp(-dr_c ** 2 / (2 * scale ** 2)) * f_sig)
            ax.plot(dr_c, model, "s--", color="seagreen", lw=1.5,
                    markersize=5, zorder=4,
                    label=r"Model $\times\,f_{\rm sig}(\Delta R)$ (inclusive)")
        if pt in result.P_vs_delta_r:
            Pv, Pe = result.P_vs_delta_r[pt]
            ax.errorbar(result.delta_r_bins, Pv, yerr=Pe, fmt="ko",
                        markersize=6, capsize=3, zorder=5,
                        label="Simulation (inclusive)")

    ax.axhline(0, color="0.55", ls="--", lw=0.7)

    # Parameter annotation
    ax.text(0.97, 0.55,
            f"Decoherence scale\n$\\sigma = {scale:.2f}$",
            transform=ax.transAxes, ha="right", fontsize=11,
            color="0.3", style="italic")

    _style_ax(ax, r"$\Delta R = \sqrt{\Delta y^2 + \Delta\phi^2}$",
              r"$P_{\Lambda_1\Lambda_2}(\Delta R)$",
              "Quantum decoherence of spin correlations")
    ax.set_xlim(0, 4)
    ax.set_ylim(-0.05, 0.40)
    ax.legend(**_LEGEND_KW)
    fig.tight_layout()
    _save(fig, output_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════
#  8.  NEW — Feed-down depolarization
# ═══════════════════════════════════════════════════════════════════════

def plot_feeddown_diagram(spin_params: Optional[SpinParams] = None,
                          output_path: Optional[Path] = None) -> Figure:
    """Visualize how Sigma0 feed-down dilutes the spin correlation signal.

    Left: composition of reconstructed Lambda sample
    Right: effective pair polarization vs feed-down fraction
    """
    if spin_params is None:
        spin_params = SpinParams()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    f_fd = spin_params.feeddown_fraction
    depol = spin_params.sigma0_depolarization

    # ── Left: bar chart of Lambda sources ──
    categories = ["Primary\n$\\Lambda$", "$\\Sigma^0 \\to \\Lambda\\gamma$\n(feed-down)"]
    fractions = [1 - f_fd, f_fd]
    pol_transfer = [1.0, depol]
    bar_colors = ["#2ca02c", "#d62728"]

    bars = ax1.bar(categories, fractions, color=bar_colors, edgecolor="white",
                   width=0.55, alpha=0.85)
    for bar, frac, pt in zip(bars, fractions, pol_transfer):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{frac:.0%}\npol. transfer: {pt:.2f}",
                 ha="center", fontsize=11, fontweight="bold")

    _style_ax(ax1, ylabel="Fraction of reconstructed $\\Lambda$",
              title="$\\Lambda$ sample composition", grid=False)
    ax1.set_ylim(0, 1.15)

    # ── Right: P_eff vs feed-down fraction ──
    f_range = np.linspace(0, 1, 200)
    f_eff = (1 - f_range) + f_range * depol
    P_pair = f_eff ** 2 * (1.0 / 3.0)

    ax2.plot(f_range * 100, P_pair, "k-", lw=2.5)
    ax2.axvline(f_fd * 100, color="#d62728", ls="--", lw=1.5,
                label=f"This simulation ({f_fd:.0%})")
    P_at_fd = ((1 - f_fd) + f_fd * depol) ** 2 / 3
    ax2.plot(f_fd * 100, P_at_fd, "ro", markersize=10, zorder=5)
    ax2.annotate(f"  $P = {P_at_fd:.3f}$",
                 (f_fd * 100, P_at_fd), fontsize=11, color="#d62728")

    # STAR and SU(6) reference
    ax2.axhline(0.181, color="orange", ls=":", lw=1.2, label="STAR (0.181)")
    ax2.axhline(1 / 3, color="royalblue", ls=":", lw=1.0,
                alpha=0.5, label="No feed-down ($P = 1/3$)")

    _style_ax(ax2, "Feed-down fraction (%)",
              r"$P_{\Lambda\bar{\Lambda}}$ (short-range)",
              "Spin signal dilution from $\\Sigma^0$ feed-down")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 0.4)
    ax2.legend(**_LEGEND_KW)

    fig.suptitle("Feed-down depolarization effect",
                 fontsize=_FONT["suptitle"], fontweight="bold")
    fig.tight_layout()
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    pair_type = "LLbar"
    alpha_prod = ALPHA_LAMBDA * ALPHA_LAMBDA_BAR

    # ── Left: signal vs background cos(theta*) ──
    sig_data = result.cos_theta_short.get(f"{pair_type}_signal", np.array([]))
    bkg_data = result.cos_theta_short.get(f"{pair_type}_background", np.array([]))
    all_data = result.cos_theta_short.get(pair_type, np.array([]))

    if len(all_data) > 20:
        bins = np.linspace(-1, 1, 21)
        ax1.hist(all_data, bins=bins, histtype="stepfilled", alpha=0.3,
                 color="0.4", edgecolor="0.3", lw=1.2, density=True,
                 label=f"All pairs ({len(all_data):,})")

        if len(sig_data) > 5:
            ax1.hist(sig_data, bins=bins, histtype="step",
                     color="#2ca02c", lw=2, density=True,
                     label=f"Same-origin ({len(sig_data):,})")
        if len(bkg_data) > 5:
            ax1.hist(bkg_data, bins=bins, histtype="step",
                     color="#d62728", lw=2, ls="--", density=True,
                     label=f"Combinatorial ({len(bkg_data):,})")

        ax1.axhline(0.5, color="0.55", ls="--", lw=0.8)

        P_all, _ = result.P_short.get(pair_type, (0, 1))
        f_sig = result.signal_fraction_short.get(pair_type, 0)
        ax1.text(0.03, 0.97,
                 f"Signal fraction: {f_sig:.1%}\n$P_{{\\rm all}} = {P_all:.3f}$",
                 transform=ax1.transAxes, va="top", fontsize=10,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white",
                           ec="0.7", alpha=0.9))
    else:
        ax1.text(0.5, 0.5, "Insufficient data", transform=ax1.transAxes,
                 ha="center", fontsize=12, color="0.4")

    _style_ax(ax1, r"$\cos\theta^*$",
              "Normalized",
              r"$\Lambda\bar{\Lambda}$ pair decomposition (short-range)")
    ax1.set_xlim(-1, 1)
    ax1.legend(**_LEGEND_KW)

    # ── Right: signal fraction vs Delta_R ──
    sig_frac_dr = result.signal_fraction_vs_dr.get(pair_type)
    if sig_frac_dr is not None and len(sig_frac_dr[0]) > 0:
        dr_c, f_vals = sig_frac_dr
        ax2.bar(dr_c, f_vals * 100, width=dr_c[1] - dr_c[0] if len(dr_c) > 1 else 0.4,
                color="steelblue", alpha=0.7, edgecolor="white")
        ax2.axhline(result.signal_fraction_short.get(pair_type, 0) * 100,
                     color="red", ls="--", lw=1.3,
                     label=f"Short-range avg ({result.signal_fraction_short.get(pair_type,0):.1%})")
    else:
        ax2.text(0.5, 0.5, "No per-bin data", transform=ax2.transAxes,
                 ha="center", fontsize=12, color="0.4")

    _style_ax(ax2, r"$\Delta R$", "Signal fraction (%)",
              "Same-origin pair enrichment")
    ax2.set_xlim(0, 3.5)
    ax2.legend(**_LEGEND_KW)

    fig.suptitle("Signal extraction — Monte Carlo truth",
                 fontsize=_FONT["suptitle"], fontweight="bold")
    fig.tight_layout()
    _save(fig, output_path)
    return fig
