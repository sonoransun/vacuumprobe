"""
Study: where does the baryon number go — gluon junction vs valence quarks.

STAR's comparison of net-baryon and net-charge stopping ("Tracking the
baryon number with nuclear collisions", Science 393, 727 (2026)) found
roughly twice as much baryon number as electric charge transported to
midrapidity, with the net-baryon rapidity distribution falling as
exp(-alpha_B * dy) from the beam, alpha_B ~ 0.64. That favors the picture
in which baryon number rides on the Y-shaped gluon junction, not on the
three valence quarks.

This study runs the simulation's baryon-transport afterburner
(junction.BaryonTransport) under both mechanisms and measures, exactly as
the experiment framed it:

  (a) the rapidity-loss spectrum dN/d(dy) and its fitted exponential slope
      (junction: shallow, 0.64 -> efficient stopping; quark: steep,
      schematic 1.4 -> baryon number stays forward);
  (b) the stopping excitation function: the fraction of transported
      baryons landing in |y| < 1 vs beam rapidity, MC against the
      closed-form truncated-exponential acceptance — on a log axis the
      decay slope IS alpha_B, which is why the junction's shallow 0.64
      still delivers baryons to midrapidity at RHIC energies;
  (c) the isobar discriminator, THE testable difference between the
      mechanisms: quark transport predicts stopped B/Q = A/Z of the beam
      (the charge rides with the baryon number), junction transport
      predicts B/Q = 2/(1 - f_s) ~ 2.3 independent of the beam (the
      junction dresses with an isospin-symmetric sea) — the Z-dependence
      STAR's Ru-96/Zr-96 comparison exploited;
  (d) the back-reaction on the spin observable: full pp events per mode.
      Junction-stopped Lambdas are unpaired and unpolarized, so they pad
      the combinatorial background — a small dip in the short-range LLbar
      signal fraction; quark transport adds no Lambdas and leaves it
      unchanged. P_short moves only within its errors either way.
"""

from __future__ import annotations

import math

import numpy as np
import matplotlib.pyplot as plt

from ..analysis import SpinCorrelationAnalyzer
from ..collisions import CollisionSimulator
from ..config import JunctionParams, SimulationConfig
from ..junction import BaryonTransport
from ..plotstyle import COLORS, brand, style_ax
from .runner import save_study

SQRT_S = 200.0
Y_ACC = 1.0  # midrapidity acceptance |y| < Y_ACC

MODES = {
    "junction": dict(color=COLORS["s1"], label="gluon junction"),
    "quark": dict(color=COLORS["s2"], label="valence quarks (schematic)"),
}

# Panel (b): stopping excitation function
SCAN_ENERGIES = [62.4, 200.0, 510.0, 900.0]  # GeV

# Panel (c): beams for the isobar discriminator, ordered by A/Z
BEAMS = [
    ("p+p", 1, 1),
    ("Ru-96", 96, 44),
    ("Zr-96", 96, 40),
    ("Au-197", 197, 79),
]


def _fit_slope(dys):
    """MLE slope of dN/d(dy) ~ exp(-a dy).

    Uses the SIGNED per-beam rapidity loss (can exceed y_beam when the
    baryon crosses into the other hemisphere); truncation at 2 y_beam
    biases 1/mean by < 1%, absorbed in the validation slack.
    """
    a = 1.0 / dys.mean()
    return a, a / np.sqrt(len(dys))


def _acceptance_fraction(a, y_beam, y_acc=Y_ACC):
    """Fraction of transported baryons in |y| < y_acc, closed form.

    dy ~ Exp(a) truncated to [0, 2 y_beam]; |y| < y_acc means
    dy in (y_beam - y_acc, y_beam + y_acc), so
    F = (exp(-a(yb - 1)) - exp(-a(yb + 1))) / (1 - exp(-2 a yb)).
    """
    return ((np.exp(-a * (y_beam - y_acc)) - np.exp(-a * (y_beam + y_acc)))
            / (1.0 - np.exp(-2.0 * a * y_beam)))


def _transport_rapidities(transport, sqrt_s, n_draws):
    """Rapidities of n_draws transport-only stopped baryons."""
    rem = transport.stopped_baryons(sqrt_s, n_pairs=n_draws // 2)
    return np.array([p.momentum.rapidity for p in rem])


def run(args) -> None:
    seed = args.seed
    schwinger = SimulationConfig().schwinger
    input_slopes = {"junction": JunctionParams().junction_slope,
                    "quark": JunctionParams().quark_slope}

    # ── (a) rapidity-loss spectra straight from the transport model ─────
    n_draws = 60_000
    slopes, spectra = {}, {}
    f_s = None
    for mode in MODES:
        tr = BaryonTransport(JunctionParams(mode=mode), schwinger,
                             np.random.default_rng(seed + 7000))
        y_beam = tr.beam_rapidity(SQRT_S)
        ys = _transport_rapidities(tr, SQRT_S, n_draws)
        # stopped_baryons alternates beams (+, -): signed rapidity loss
        signed = np.empty_like(ys)
        signed[0::2] = y_beam - ys[0::2]
        signed[1::2] = y_beam + ys[1::2]
        a, a_err = _fit_slope(signed)
        slopes[mode] = (a, a_err, tr.slope)
        spectra[mode] = signed
        f_s = tr.strange_fraction
    y_beam = BaryonTransport.beam_rapidity(SQRT_S)

    # ── (b) stopping vs beam rapidity: MC vs closed form ────────────────
    n_scan = 40_000
    rng_scan = np.random.default_rng(seed + 8000)
    scan = {}
    scan_ybs = [BaryonTransport.beam_rapidity(s) for s in SCAN_ENERGIES]
    for mode in MODES:
        tr = BaryonTransport(JunctionParams(mode=mode), schwinger, rng_scan)
        fracs, errs, analytic = [], [], []
        for sqrt_s, yb in zip(SCAN_ENERGIES, scan_ybs):
            ys = _transport_rapidities(tr, sqrt_s, n_scan)
            f_an = float(_acceptance_fraction(tr.slope, yb))
            fracs.append(float(np.mean(np.abs(ys) < Y_ACC)))
            # binomial error at the analytic rate (safe at low counts)
            errs.append(math.sqrt(f_an * (1.0 - f_an) / len(ys)))
            analytic.append(f_an)
        scan[mode] = dict(mc=fracs, err=errs, analytic=analytic)

    # ── (c) isobar discriminator: stopped B/Q per beam ──────────────────
    n_iso = 30_000
    rng_iso = np.random.default_rng(seed + 9000)
    iso = {mode: dict(ratio=[], err=[]) for mode in MODES}
    a_over_z = [A / Z for _, A, Z in BEAMS]
    for name, A, Z in BEAMS:
        for mode in MODES:
            tr = BaryonTransport(JunctionParams(mode=mode), schwinger,
                                 rng_iso, z_over_a=Z / A)
            rem = tr.stopped_baryons(SQRT_S, n_pairs=n_iso // 2)
            n_b = len(rem)
            q = float(sum(p.particle_data.charge for p in rem))
            p_hat = q / n_b  # charged (proton) share of the stopped baryons
            iso[mode]["ratio"].append(n_b / q)
            # sigma(B/Q) from binomial Q: sqrt((1-p) / (n p^3))
            iso[mode]["err"].append(
                math.sqrt((1.0 - p_hat) / (n_b * p_hat ** 3)))
    band_val = 2.0 / (1.0 - f_s)

    # ── (d) back-reaction on the spin signal: full pp events per mode ───
    n_ev = max(3000, args.events // 20)
    back_modes = ["off", "junction", "quark"]
    back = {}
    for mode in back_modes:
        cfg = SimulationConfig(sqrt_s=SQRT_S, n_events=n_ev,
                               random_seed=seed,
                               junction=JunctionParams(mode=mode))
        print(f"    events ({mode}): {n_ev:,} pp @ {SQRT_S:g} GeV",
              end="\r")
        events = CollisionSimulator(cfg).generate_events()
        res = SpinCorrelationAnalyzer(cfg).analyze_events(events)
        f_sig = res.signal_fraction_short["LLbar"]
        n_pairs = res.n_pairs_short["LLbar"]
        p_short, p_err = res.P_short["LLbar"]
        back[mode] = dict(
            f_sig=f_sig,
            f_sig_err=math.sqrt(f_sig * (1.0 - f_sig) / n_pairs),
            n_pairs_short=n_pairs,
            P_short=p_short, P_short_err=p_err,
        )
    print()

    # ════ Figure ════════════════════════════════════════════════════════
    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(
        2, 2, figsize=(12.8, 10.4))

    # ── Panel (a): rapidity-loss spectra + fitted slopes ────────────────
    bins = np.linspace(0, y_beam, 36)
    widths = np.diff(bins)
    for mode, sty in MODES.items():
        d = spectra[mode]
        counts, edges = np.histogram(d, bins=bins)
        # per-draw density so the pdf overlay a*exp(-a dy) matches directly
        density = counts / (len(d) * widths)
        centers = 0.5 * (edges[:-1] + edges[1:])
        keep = density > 0
        ax_a.plot(centers[keep], density[keep], "o", color=sty["color"],
                  markersize=4.5, markeredgecolor=COLORS["surface"],
                  markeredgewidth=0.8)
        a, a_err, _ = slopes[mode]
        xf = np.linspace(0, y_beam, 200)
        ax_a.plot(xf, a * np.exp(-a * xf), color=sty["color"],
                  linewidth=1.8, linestyle=(0, (4, 3)))
        ax_a.annotate(
            f"{sty['label']}\n"
            rf"fit $\alpha_B = {a:.3f} \pm {a_err:.3f}$"
            f"  (input {slopes[mode][2]:.2f})",
            xy=(0.34, 0.72 if mode == "junction" else 0.30),
            xycoords="axes fraction", fontsize=10, color=sty["color"])
    ax_a.axvline(y_beam - Y_ACC, color=COLORS["axis"], linewidth=1.0,
                 linestyle=(0, (2, 3)))
    ax_a.annotate("midrapidity\nacceptance", xy=(y_beam - Y_ACC, 2.2e-3),
                  xytext=(-6, 0), textcoords="offset points",
                  ha="right", fontsize=8.5, color=COLORS["muted"])
    ax_a.set_yscale("log")
    ax_a.set_xlim(0, y_beam)
    style_ax(ax_a, r"rapidity loss  $\delta y = y_{beam} - y$",
             r"$dN/d(\delta y)$  (normalized)",
             "How far the baryon number travels")

    # ── Panel (b): stopping vs beam rapidity ────────────────────────────
    yb_grid = np.linspace(3.95, 7.15, 240)
    for mode, sty in MODES.items():
        ax_b.plot(yb_grid, _acceptance_fraction(input_slopes[mode], yb_grid),
                  color=sty["color"], linewidth=1.8, linestyle=(0, (4, 3)))
        d = scan[mode]
        ax_b.errorbar(scan_ybs, d["mc"], yerr=d["err"], fmt="o",
                      color=sty["color"], markersize=6,
                      markeredgecolor=COLORS["surface"],
                      markeredgewidth=0.9, linestyle="none", zorder=4)
        up = mode == "junction"
        for yb, f, sqrt_s in zip(scan_ybs, d["mc"], SCAN_ENERGIES):
            # junction: above the point; quark: below-left, clear of the
            # dashed curve descending through the point
            ax_b.annotate(f"{sqrt_s:g}", xy=(yb, f),
                          xytext=(0, 7) if up else (-7, -7),
                          textcoords="offset points",
                          ha="center" if up else "right",
                          va="bottom" if up else "top",
                          fontsize=8.5, color=COLORS["muted"])
    ax_b.annotate(r"gluon junction ($\alpha_B = 0.64$)",
                  xy=(0.40, 0.87), xycoords="axes fraction",
                  fontsize=10, color=COLORS["s1"])
    ax_b.annotate(r"valence quarks ($\alpha = 1.4$)",
                  xy=(0.40, 0.46), xycoords="axes fraction",
                  fontsize=10, color=COLORS["s2"])
    ax_b.annotate(
        r"on this axis the decay slope IS $\alpha_B$ —"
        "\nthe junction's shallow 0.64 is why RHIC still\n"
        "sees stopped baryons at 200 GeV"
        "\n(points labeled by $\\sqrt{s}$ in GeV)",
        xy=(0.03, 0.05), xycoords="axes fraction", va="bottom",
        fontsize=8.5, color=COLORS["ink2"])
    ax_b.set_yscale("log")
    ax_b.set_xlim(yb_grid[0], yb_grid[-1])
    ax_b.set_ylim(1.2e-4, 0.3)
    style_ax(ax_b, r"beam rapidity  $y_{beam}$",
             rf"fraction of transported baryons in $|y| < {Y_ACC:g}$",
             "Stopping vs beam rapidity")

    # ── Panel (c): the isobar discriminator ─────────────────────────────
    xs_line = np.array([0.82, 2.68])
    ax_c.plot(xs_line, xs_line, color=COLORS["muted"],
              linestyle=(0, (4, 4)), linewidth=1.2, zorder=2)
    ax_c.axhspan(band_val - 0.06, band_val + 0.06, color=COLORS["band"],
                 alpha=0.12, linewidth=0)
    ax_c.errorbar(a_over_z, iso["quark"]["ratio"],
                  yerr=iso["quark"]["err"], fmt="s", color=COLORS["s2"],
                  markersize=7, markeredgecolor=COLORS["surface"],
                  markeredgewidth=1.0, linestyle="none", zorder=4)
    ax_c.errorbar(a_over_z, iso["junction"]["ratio"],
                  yerr=iso["junction"]["err"], fmt="o", color=COLORS["s1"],
                  markersize=7, markeredgecolor=COLORS["surface"],
                  markeredgewidth=1.0, linestyle="none", zorder=4)
    ax_c.set_xlim(0.82, 2.68)
    ax_c.set_ylim(0.75, 2.8)
    # rotate the identity-line label to lie along the line on screen
    p1 = ax_c.transData.transform((1.2, 1.2))
    p2 = ax_c.transData.transform((2.2, 2.2))
    rot = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
    ax_c.annotate("quark transport: $B/Q = A/Z$", xy=(1.62, 1.62),
                  xytext=(0, 9), textcoords="offset points", ha="center",
                  rotation=rot, rotation_mode="anchor",
                  fontsize=9.5, color=COLORS["muted"])
    ax_c.annotate(
        rf"junction: beam-independent  ($B/Q = 2/(1-f_s) = {band_val:.2f}$)",
        xy=(0.03, band_val + 0.09), xycoords=("axes fraction", "data"),
        va="bottom", fontsize=9.5, color=COLORS["s1"])
    ax_c.annotate(
        "the junction dresses with an isospin-symmetric sea;\n"
        "the valence charge rides with the baryon number —\n"
        "STAR's Ru-96/Zr-96 comparison exploited exactly this",
        xy=(0.97, 0.05), xycoords="axes fraction", ha="right", va="bottom",
        fontsize=8.5, color=COLORS["ink2"])
    ax_c.set_xticks(a_over_z,
                    [name if name != "Au-197" else "\nAu-197"
                     for name, _, _ in BEAMS])
    style_ax(ax_c, r"beam  $A/Z$",
             r"stopped-baryon  $B/Q$   ($\sqrt{s} = 200$ GeV)",
             "The isobar discriminator — the testable difference")

    # ── Panel (d): back-reaction on the spin signal ─────────────────────
    back_sty = {
        "off": dict(color=COLORS["ctrl"], label="transport off",
                    fmt="o", filled=False),
        "junction": dict(color=COLORS["s1"], label="gluon junction",
                         fmt="o", filled=True),
        "quark": dict(color=COLORS["s2"], label="valence quarks",
                      fmt="s", filled=True),
    }
    f_vals = [back[m]["f_sig"] for m in back_modes]
    f_errs = [back[m]["f_sig_err"] for m in back_modes]
    lo = min(f_vals) - 5.0 * max(f_errs)
    hi = max(f_vals) + 8.0 * max(f_errs)
    for i, mode in enumerate(back_modes):
        sty = back_sty[mode]
        b = back[mode]
        face = sty["color"] if sty["filled"] else COLORS["surface"]
        ax_d.errorbar([i], [b["f_sig"]], yerr=[b["f_sig_err"]],
                      fmt=sty["fmt"], color=sty["color"],
                      markerfacecolor=face, markersize=9,
                      markeredgecolor=sty["color"] if not sty["filled"]
                      else COLORS["surface"],
                      markeredgewidth=1.2, linestyle="none", zorder=4)
        ax_d.annotate(rf"$f_{{sig}} = {b['f_sig']:.3f}$",
                      xy=(i, b["f_sig"] + b["f_sig_err"]), xytext=(0, 8),
                      textcoords="offset points", ha="center",
                      fontsize=9.5, color=sty["color"])
        ax_d.annotate(
            rf"$P_{{short}} = {b['P_short']:.3f} \pm {b['P_short_err']:.3f}$",
            xy=(i, b["f_sig"] - b["f_sig_err"]), xytext=(0, -14),
            textcoords="offset points", ha="center", va="top",
            fontsize=9, color=COLORS["ink2"])
    ax_d.annotate(
        r"junction-stopped $\Lambda$'s are unpaired and unpolarized"
        "\n" + r"$\rightarrow$ pure combinatorial background: a small"
        r" $f_{sig}$ dip;"
        "\n" + r"quark transport adds no $\Lambda$'s $\rightarrow$ unchanged."
        r"  $P_{short}$ moves only within errors.",
        xy=(0.5, 0.97), xycoords="axes fraction", ha="center", va="top",
        fontsize=9, color=COLORS["ink2"])
    ax_d.set_xticks(range(len(back_modes)),
                    [back_sty[m]["label"] for m in back_modes])
    ax_d.set_xlim(-0.6, len(back_modes) - 0.4)
    ax_d.set_ylim(lo, hi)
    style_ax(ax_d, None,
             r"signal fraction $f_{sig}$  (short-range $\Lambda\bar\Lambda$)",
             "Back-reaction on the spin signal")

    fig.suptitle("Baryon-number transport: the gluon junction carries it")
    fig.tight_layout(rect=(0, 0.025, 1, 0.965))
    brand(fig, note=f"pp sqrt(s)={SQRT_S:g} GeV - {n_draws:,} spectrum + "
                    f"{n_scan:,}/pt scan + {n_iso:,}/beam isobar draws - "
                    f"3 x {n_ev:,} events - seed {seed}")

    payload = {
        "sqrt_s": SQRT_S,
        "y_beam": y_beam,
        "acceptance_y": Y_ACC,
        "n_transport_draws": n_draws,
        "strange_fraction_derived": f_s,
        "slopes": {m: {"fitted": s[0], "fitted_err": s[1], "input": s[2]}
                   for m, s in slopes.items()},
        "energy_scan": {
            "sqrt_s": SCAN_ENERGIES,
            "y_beam": scan_ybs,
            "n_draws_per_point": n_scan,
            **{m: {"mc_fraction": scan[m]["mc"],
                   "mc_err": scan[m]["err"],
                   "analytic_fraction": scan[m]["analytic"]}
               for m in MODES},
        },
        "isobar": {
            "sqrt_s": SQRT_S,
            "n_draws_per_beam": n_iso,
            "junction_band_B_over_Q": band_val,
            "junction_spread": (max(iso["junction"]["ratio"])
                                - min(iso["junction"]["ratio"])),
            "beams": [
                {"name": name, "A": A, "Z": Z, "a_over_z": A / Z,
                 "quark_B_over_Q": iso["quark"]["ratio"][i],
                 "quark_err": iso["quark"]["err"][i],
                 "junction_B_over_Q": iso["junction"]["ratio"][i],
                 "junction_err": iso["junction"]["err"][i]}
                for i, (name, A, Z) in enumerate(BEAMS)],
        },
        "spin_backreaction": {
            "n_events_per_mode": n_ev,
            **{m: back[m] for m in back_modes},
        },
        "reference": "STAR, Science 393, 727 (2026), 10.1126/science.ads5962",
    }
    save_study("junction", fig, payload, args.output)

    # Validation
    for mode in MODES:
        a, a_err, target = slopes[mode]
        assert abs(a - target) < 5 * a_err + 0.01, (mode, a, target)
    for mode in MODES:
        for f, fe, fa in zip(scan[mode]["mc"], scan[mode]["err"],
                             scan[mode]["analytic"]):
            assert abs(f - fa) < 4 * fe + 1e-9, (mode, f, fa)
    for i, (name, A, Z) in enumerate(BEAMS):
        r, e = iso["quark"]["ratio"][i], iso["quark"]["err"][i]
        assert abs(r - A / Z) <= 3 * e + 1e-9, (name, r, A / Z)
    spread = max(iso["junction"]["ratio"]) - min(iso["junction"]["ratio"])
    assert spread < 0.25, iso["junction"]["ratio"]
    print(f"    slopes recovered within errors; energy-scan MC matches the "
          f"closed form at all {len(SCAN_ENERGIES)} energies x 2 mechanisms")
    print(f"    isobar: quark B/Q tracks A/Z; junction flat at "
          f"{band_val:.2f} (spread {spread:.3f})  (STAR: ~2.3, "
          f"beam-independent)")
    print("    back-reaction f_sig: " + ", ".join(
        f"{m} = {back[m]['f_sig']:.3f}" for m in back_modes))
