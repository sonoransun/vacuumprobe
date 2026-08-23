"""
Study: a CHSH Bell test built from the hyperon decay daughters.

The weak decay makes each hyperon its own spin analyzer: for a pair with
joint daughter pdf (1/16pi^2)[1 + a1 P1.p1 + a2 P2.p2 + a1 a2 p1^T C p2],
the estimator E_hat(u,v) = 9/(a1 a2) <(p1.u)(p2.v)> recovers the spin
correlation matrix element u^T C v, so the CHSH combination S can be
formed from daughter directions alone. The classical spin-vector models
simulated here (an isotropically distributed pair axis, C = +/-I/3) are
doubly limited: local hidden variables cap |S| at 2, and the axis average
already caps them at 2 sqrt(2)/3 ~ 0.94 — far below the bound — while the quantum singlet (C = -I) saturates
Tsirelson's 2 sqrt(2). The second panel folds in the generator's Gaussian
decoherence: S(Delta_R) = 2 sqrt(2) exp(-Delta_R^2 / 2 sigma^2) falls
below the classical bound at DR* = sigma sqrt(ln 2), delimiting the
separation window where a Bell violation from vacuum pairs is observable
at all.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from ..config import PairSpinHypothesis, SpinParams
from ..particles import ALPHA_LAMBDA, ALPHA_LAMBDA_BAR
from ..plotstyle import COLORS, brand, ref_line, style_ax, zero_line
from .runner import ALPHA_PROD, HYP_COLORS, get_pair_arrays, save_study

H = PairSpinHypothesis

SQRT2 = float(np.sqrt(2.0))
TSIRELSON = 2.0 * SQRT2          # quantum bound
CLASSICAL_BOUND = 2.0            # CHSH local-hidden-variable bound
VECTOR_CEILING = 2.0 * SQRT2 / 3.0  # classical polarization vectors + decays

# Analyzer axes: a, a' read the Lambda daughter, b, b' the Lambda-bar's.
_A = np.array([1.0, 0.0, 0.0])
_AP = np.array([0.0, 0.0, 1.0])
_B = np.array([1.0, 0.0, 1.0]) / SQRT2
_BP = np.array([1.0, 0.0, -1.0]) / SQRT2

_N_BOOT = 200


def _sample_linear_costheta(a: np.ndarray,
                            rng: np.random.Generator) -> np.ndarray:
    """Inverse-CDF draw from pdf 0.5 (1 + a x) on [-1, 1], per-element slope.

    Same quadratic inversion as runner.sample_costheta_from_P, with the
    slope passed directly instead of baked in as ALPHA_PROD * P.
    """
    u = rng.random(a.size)
    lin = 2.0 * u - 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        disc = np.sqrt(np.maximum(0.25 - a * (0.5 - 0.25 * a - u), 0.0))
        quad = (-0.5 + disc) / (0.5 * a)
    return np.clip(np.where(np.abs(a) < 1e-9, lin, quad), -1.0, 1.0)


def _uniform_sphere(n: int, rng: np.random.Generator) -> np.ndarray:
    ct = 2.0 * rng.random(n) - 1.0
    phi = 2.0 * np.pi * rng.random(n)
    st = np.sqrt(1.0 - ct**2)
    return np.column_stack([st * np.cos(phi), st * np.sin(phi), ct])


def _sample_about_axis(axis: np.ndarray, slope: np.ndarray,
                       rng: np.random.Generator) -> np.ndarray:
    """Unit vectors with cos(theta) about each `axis` row ~ 0.5(1 + slope c)."""
    ct = _sample_linear_costheta(slope, rng)
    phi = 2.0 * np.pi * rng.random(len(axis))
    st = np.sqrt(1.0 - ct**2)
    # Per-row orthonormal frame; switch reference where axis is near z
    ref = np.where((np.abs(axis[:, 2]) > 0.9)[:, None],
                   [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    e1 = np.cross(ref, axis)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(axis, e1)
    return (ct[:, None] * axis
            + st[:, None] * (np.cos(phi)[:, None] * e1
                             + np.sin(phi)[:, None] * e2))


def _daughters_classical(n: int, rng: np.random.Generator,
                         singlet: bool) -> tuple[np.ndarray, np.ndarray]:
    """Classical spin vectors s1 = n, s2 = +/-n; daughters INDEPENDENT
    given the spins, each from (1/4pi)(1 + alpha_i s_i . p_i)."""
    axis = _uniform_sphere(n, rng)
    p1 = _sample_about_axis(axis, np.full(n, ALPHA_LAMBDA), rng)
    p2 = _sample_about_axis(-axis if singlet else axis,
                            np.full(n, ALPHA_LAMBDA_BAR), rng)
    return p1, p2


def _daughters_uncorrelated(n: int, rng: np.random.Generator
                            ) -> tuple[np.ndarray, np.ndarray]:
    """s1 = s2 = 0: both daughters isotropic."""
    return _uniform_sphere(n, rng), _uniform_sphere(n, rng)


def _daughters_quantum_singlet(n: int, rng: np.random.Generator,
                               c_factor: float | np.ndarray = -1.0
                               ) -> tuple[np.ndarray, np.ndarray]:
    """C = c_factor * I with P1 = P2 = 0: p1 uniform, then p2 from the
    linear pdf in t = p1.p2 with slope alpha1 alpha2 c_factor."""
    p1 = _uniform_sphere(n, rng)
    slope = ALPHA_PROD * c_factor * np.ones(n)
    p2 = _sample_about_axis(p1, slope, rng)
    return p1, p2


def _chsh(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator,
          n_boot: int = _N_BOOT) -> tuple[float, float, dict]:
    """Signed S, bootstrap error, and the four E_hat values.

    E_hat(u, v) = 9/(alpha1 alpha2) <(p1.u)(p2.v)> estimates u^T C v.
    All four analyzer settings are evaluated on the SAME sampled decays —
    a simulation (unlike an experiment) may reuse events across settings;
    the estimator stays unbiased and only the bootstrap error, taken over
    pairs, sees the shared fluctuations. Sign layout: with these axes the
    combination S = E(a,b) + E(a,b') + E(a',b) - E(a',b') is the CHSH
    assignment they maximize (the textbook minus-on-E(a,b') form
    corresponds to b' -> -b'; any single minus is a valid CHSH).
    """
    scale = 9.0 / ALPHA_PROD
    w_ab = scale * (p1 @ _A) * (p2 @ _B)
    w_abp = scale * (p1 @ _A) * (p2 @ _BP)
    w_apb = scale * (p1 @ _AP) * (p2 @ _B)
    w_apbp = scale * (p1 @ _AP) * (p2 @ _BP)
    per_pair = w_ab + w_abp + w_apb - w_apbp

    n = len(per_pair)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        boot[b] = per_pair[rng.integers(0, n, size=n)].mean()
    E = {"E(a,b)": float(w_ab.mean()), "E(a,b')": float(w_abp.mean()),
         "E(a',b)": float(w_apb.mean()), "E(a',b')": float(w_apbp.mean())}
    return float(per_pair.mean()), float(boot.std()), E


def run(args) -> None:
    pa = get_pair_arrays(args.events, args.seed)
    rng = np.random.default_rng(args.seed + 6000)
    n = int(pa.same_origin.sum())
    sigma = SpinParams().decoherence_scale
    dr_star = sigma * float(np.sqrt(np.log(2.0)))

    # (label, color, marker, open marker, (p1, p2), analytic |S|)
    # The two singlets share s5 and pair visually as filled vs open.
    scenarios = [
        ("classical aligned", HYP_COLORS[H.ALIGNED], "o", False,
         _daughters_classical(n, rng, singlet=False), VECTOR_CEILING),
        ("classical singlet", HYP_COLORS[H.SINGLET], "o", True,
         _daughters_classical(n, rng, singlet=True), VECTOR_CEILING),
        ("uncorrelated", HYP_COLORS[H.UNCORRELATED], "o", False,
         _daughters_uncorrelated(n, rng), 0.0),
        ("quantum singlet", HYP_COLORS[H.SINGLET], "o", False,
         _daughters_quantum_singlet(n, rng), TSIRELSON),
    ]

    payload: dict = {
        "n_events": pa.n_events, "seed": pa.seed, "n_same_origin_pairs": n,
        "n_bootstrap": _N_BOOT,
        "axes": {"a": _A, "a'": _AP, "b": _B, "b'": _BP},
        "sign_layout": "S = E(a,b) + E(a,b') + E(a',b) - E(a',b')",
        "bounds": {"classical_chsh": CLASSICAL_BOUND, "tsirelson": TSIRELSON,
                   "classical_vector_ceiling": VECTOR_CEILING},
        "hypotheses": {},
    }

    results = {}
    for name, _c, _m, _o, (p1, p2), s_true in scenarios:
        S, err, E = _chsh(p1, p2, rng)
        results[name] = (abs(S), err)
        payload["hypotheses"][name] = {
            "S_signed": S, "S_abs": abs(S), "S_err": err,
            "S_true_abs": s_true, "E": E,
        }

    # Validate against the analytic values before saving anything
    pulls = {}
    for name, truth in [("classical aligned", VECTOR_CEILING),
                        ("quantum singlet", TSIRELSON),
                        ("uncorrelated", 0.0)]:
        s_abs, err = results[name]
        pulls[name] = (s_abs - truth) / err
        print(f"  CHSH {name}: |S| = {s_abs:.4f} ± {err:.4f}"
              f"  (truth {truth:.4f}, pull {pulls[name]:+.1f} sigma)")
    payload["validation_pulls"] = pulls
    bad = {k: v for k, v in pulls.items() if abs(v) > 3.0}
    if bad:
        raise RuntimeError(f"CHSH validation failed (>3 sigma): {bad}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # ── Panel 1: |S| per hypothesis vs the three bounds ──
    # Each scenario's analytic truth IS one of the reference levels
    # (ceiling, Tsirelson, zero), so the bounds double as truth lines.
    zero_line(ax1)
    ref_line(ax1, VECTOR_CEILING,
             r"classical-vector ceiling $2\sqrt{2}/3$",
             color=COLORS["muted"])
    ref_line(ax1, CLASSICAL_BOUND, r"classical bound $|S| = 2$",
             color=COLORS["ink2"])
    ref_line(ax1, TSIRELSON, r"Tsirelson $2\sqrt{2}$",
             color=HYP_COLORS[H.SINGLET], x=0.30)
    for x, (name, color, marker, open_, _pp, s_true) in enumerate(scenarios):
        s_abs, err = results[name]
        ax1.errorbar(
            x, s_abs, yerr=err, fmt=marker, color=color, markersize=7,
            capsize=2.5, zorder=5,
            markerfacecolor="none" if open_ else color,
            markeredgecolor=color if open_ else COLORS["surface"],
            markeredgewidth=1.5 if open_ else 1)
    ax1.set_xticks(range(len(scenarios)))
    ax1.set_xticklabels([s[0].replace(" ", "\n") for s in scenarios],
                        fontsize=9.5)
    for tick, sc in zip(ax1.get_xticklabels(), scenarios):
        tick.set_color(sc[1])
    ax1.set_xlim(-0.6, len(scenarios) - 0.4)
    ax1.set_ylim(-0.18, 3.15)
    style_ax(ax1, None, r"$|S|$", "CHSH from daughter directions")

    # ── Panel 2: decoherence closes the Bell window ──
    s5 = HYP_COLORS[H.SINGLET]
    dr_fine = np.linspace(0.0, 2.0, 200)
    curve = TSIRELSON * np.exp(-dr_fine**2 / (2.0 * sigma**2))
    ax2.plot(dr_fine, curve, color=s5, lw=1.8, linestyle=(0, (5, 3)))
    ax2.text(1.97, 2.32, r"$|S| = 2\sqrt{2}\;e^{-\Delta R^2/2\sigma^2}$",
             fontsize=12.5, color=COLORS["ink"], ha="right", va="bottom")
    ax2.text(1.97, 2.24, rf"$\sigma = {sigma}$", fontsize=10,
             color=COLORS["ink2"], ha="right", va="top")

    # Binned MC check: quantum-singlet sampler with each pair's decohered
    # correlation. Generation applies sqrt(D) per spin so the pair carries
    # exactly D (SpinCorrelator.apply_pair_decoherence); with P1 = P2 = 0
    # here, D lands directly on the pair correlation, C = -D * I.
    same_dr = pa.delta_r[pa.same_origin]
    dr_edges = np.linspace(0.0, 2.0, 7)
    dr_mean, s_bin, e_bin, n_bin = [], [], [], []
    for k in range(len(dr_edges) - 1):
        m = (same_dr >= dr_edges[k]) & (same_dr < dr_edges[k + 1])
        nk = int(m.sum())
        if nk < 25:
            continue
        d = np.exp(-same_dr[m]**2 / (2.0 * sigma**2))
        p1, p2 = _daughters_quantum_singlet(nk, rng, c_factor=-d)
        S, err, _ = _chsh(p1, p2, rng)
        dr_mean.append(float(same_dr[m].mean()))
        s_bin.append(abs(S))
        e_bin.append(err)
        n_bin.append(nk)
    ax2.errorbar(dr_mean, s_bin, yerr=e_bin, fmt="o", color=s5,
                 markersize=6.5, capsize=2.5, zorder=5,
                 markeredgecolor=COLORS["surface"], markeredgewidth=1)
    ax2.text(1.22, 1.52, "decohered singlet MC",
             fontsize=9.5, color=s5, ha="left", va="bottom")
    payload["decoherence"] = {
        "sigma": sigma, "dr_star": dr_star,
        "curve": "2*sqrt(2)*exp(-dr^2/(2*sigma^2))",
        "dr_edges": dr_edges, "dr_mean": dr_mean,
        "S_abs": s_bin, "S_err": e_bin, "n_pairs": n_bin,
    }

    ax2.axvspan(0.0, dr_star, color=s5, alpha=0.08, linewidth=0)
    ax2.text(dr_star / 2, 0.14, r"Bell window ($|S| > 2$)",
             fontsize=9.5, color=s5, ha="center", va="bottom")
    ax2.axvline(dr_star, color=COLORS["accent"], lw=1.2, zorder=2)
    ax2.annotate(rf"$\Delta R^* = \sigma\sqrt{{\ln 2}} = {dr_star:.2f}$",
                 (dr_star, 0.42), xytext=(5, 0),
                 textcoords="offset points", ha="left", va="bottom",
                 fontsize=10, color=COLORS["accent"])
    ref_line(ax2, CLASSICAL_BOUND, color=COLORS["ink2"])
    ref_line(ax2, TSIRELSON, color=s5)
    ax2.set_xlim(0.0, 2.0)
    ax2.set_ylim(0.0, 3.15)
    style_ax(ax2, r"$\Delta R$", r"$|S|$",
             "Decoherence closes the Bell window")

    fig.suptitle("Bell test: the hyperon decay is its own spin analyzer")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    brand(fig, note=f"pp sqrt(s)=200 GeV - {pa.n_events:,} events"
                    f" - seed {pa.seed} - {n:,} same-origin pairs")
    save_study("bell", fig, payload, args.output)
