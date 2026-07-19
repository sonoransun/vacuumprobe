"""
Full analysis chain: pair finding, kinematic cuts, and spin correlation measurement.

Implements the STAR-style analysis pipeline:
1. Select Lambda/Lambda-bar candidates passing kinematic cuts
2. Form pairs and classify as short-range or long-range
3. Compute cos(theta*) for each pair
4. Extract P_{Lambda1,Lambda2} from angular distributions
5. Study correlation as a function of pair separation Delta_R
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from .config import SimulationConfig
from .collisions import CollisionEvent
from .kinematics import delta_r, delta_phi
from .observables import (
    cos_theta_star_from_daughters,
    extract_polarization,
    sample_cos_theta_star,
)
from .particles import ALPHA_LAMBDA, ALPHA_LAMBDA_BAR
from .spin import expected_correlation_su6, expected_correlation_burkardt_jaffe
from .string_fragmentation import GeneratedParticle


def _is_same_origin(p: "PairInfo") -> bool:
    """MC truth: both particles came from the same Schwinger pair."""
    return (p.lambda1.origin_pair is not None and
            p.lambda1.origin_pair == p.lambda2.origin_pair)


@dataclass
class PairInfo:
    """Information about a Lambda-Lambda pair for analysis."""
    lambda1: GeneratedParticle
    lambda2: GeneratedParticle
    pair_type: str  # "LLbar", "LL", "LbarLbar"
    delta_y: float
    delta_phi_val: float
    delta_r_val: float
    is_short_range: bool
    cos_theta_star: float


@dataclass
class AnalysisResult:
    """Results from the spin correlation analysis."""
    collision_type: str
    sqrt_s: float
    n_events: int
    n_pairs_short: dict[str, int] = field(default_factory=dict)
    n_pairs_long: dict[str, int] = field(default_factory=dict)

    # Extracted polarizations (inclusive: signal + combinatorial background)
    P_short: dict[str, tuple[float, float]] = field(default_factory=dict)
    P_long: dict[str, tuple[float, float]] = field(default_factory=dict)

    # Signal-extracted polarizations (same-origin pairs only)
    P_signal_short: dict[str, tuple[float, float]] = field(default_factory=dict)
    signal_fraction_short: dict[str, float] = field(default_factory=dict)

    # cos(theta*) distributions
    cos_theta_short: dict[str, np.ndarray] = field(default_factory=dict)
    cos_theta_long: dict[str, np.ndarray] = field(default_factory=dict)

    # P vs Delta_R
    delta_r_bins: Optional[np.ndarray] = None
    P_vs_delta_r: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    # Signal fraction vs Delta_R per pair type (for signal extraction plot)
    signal_fraction_vs_dr: dict[str, tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )

    # Particle kinematics
    lambda_pt: np.ndarray = field(default_factory=lambda: np.array([]))
    lambda_rapidity: np.ndarray = field(default_factory=lambda: np.array([]))
    multiplicity: np.ndarray = field(default_factory=lambda: np.array([]))


class SpinCorrelationAnalyzer:
    """Performs the full spin correlation analysis on collision events."""

    PAIR_TYPES = ["LLbar", "LL", "LbarLbar"]

    def __init__(self, config: SimulationConfig,
                 dr_max: float = 3.0, n_dr_bins: int = 6):
        self.config = config
        self.cuts = config.cuts
        self.dr_max = dr_max
        self.n_dr_bins = n_dr_bins
        # Only consumed in truth decay mode (cos theta* sampling)
        self.rng = np.random.default_rng(config.random_seed)

    def passes_cuts(self, particle: GeneratedParticle) -> bool:
        """Check if a Lambda/Lambda-bar passes kinematic cuts."""
        mom = particle.momentum
        pt = mom.pt
        y = mom.rapidity

        return (self.cuts.pt_min <= pt <= self.cuts.pt_max and
                abs(y) <= self.cuts.rapidity_max)

    def classify_pair(self, p1: GeneratedParticle,
                      p2: GeneratedParticle) -> tuple[bool, float, float, float]:
        """Classify a pair as short-range or long-range.

        Returns: (is_short_range, delta_y, dphi, dr)
        """
        y1 = p1.momentum.rapidity
        y2 = p2.momentum.rapidity
        phi1 = p1.momentum.phi
        phi2 = p2.momentum.phi

        dy = abs(y1 - y2)
        dphi = abs(delta_phi(phi1, phi2))
        dr = delta_r(y1, phi1, y2, phi2)

        is_short = (dy < self.cuts.short_range_dy and
                    dphi < self.cuts.short_range_dphi)

        return is_short, dy, dphi, dr

    def analyze_events(self, events: list[CollisionEvent]) -> AnalysisResult:
        """Run the full analysis on a set of collision events.

        This is the main analysis method that:
        1. Applies kinematic cuts
        2. Forms Lambda pairs
        3. Computes cos(theta*) for each pair
        4. Extracts spin correlations
        """
        result = AnalysisResult(
            collision_type=self.config.collision_type.value,
            sqrt_s=self.config.sqrt_s,
            n_events=len(events),
        )

        # Collect all pairs
        all_pairs: dict[str, list[PairInfo]] = {pt: [] for pt in self.PAIR_TYPES}

        # In "physical" mode the observable comes from the stored decay
        # daughters and the analyzer consumes no randomness at all.
        use_daughters = self.config.spin.decay_mode == "physical"

        hypothesis = self.config.spin.pair_spin_hypothesis

        def _cos_theta_star(p1: GeneratedParticle, p2: GeneratedParticle) -> float:
            if use_daughters:
                return cos_theta_star_from_daughters(p1, p2)
            return sample_cos_theta_star(p1, p2, self.rng, hypothesis)

        # Collect Lambda kinematics
        all_lambda_pt = []
        all_lambda_y = []
        all_mult = []

        for event in events:
            all_mult.append(event.multiplicity)

            # Get Lambdas and Lambda-bars passing cuts
            lambdas = [p for p in event.lambdas if self.passes_cuts(p)]
            lambda_bars = [p for p in event.lambda_bars if self.passes_cuts(p)]

            for lam in lambdas:
                all_lambda_pt.append(lam.momentum.pt)
                all_lambda_y.append(lam.momentum.rapidity)
            for lbar in lambda_bars:
                all_lambda_pt.append(lbar.momentum.pt)
                all_lambda_y.append(lbar.momentum.rapidity)

            # Form Lambda-Lambda-bar pairs
            for lam in lambdas:
                for lbar in lambda_bars:
                    is_short, dy, dphi, dr = self.classify_pair(lam, lbar)
                    cts = _cos_theta_star(lam, lbar)
                    all_pairs["LLbar"].append(PairInfo(
                        lambda1=lam, lambda2=lbar,
                        pair_type="LLbar",
                        delta_y=dy, delta_phi_val=dphi, delta_r_val=dr,
                        is_short_range=is_short,
                        cos_theta_star=cts,
                    ))

            # Form Lambda-Lambda pairs
            for i in range(len(lambdas)):
                for j in range(i + 1, len(lambdas)):
                    is_short, dy, dphi, dr = self.classify_pair(
                        lambdas[i], lambdas[j]
                    )
                    cts = _cos_theta_star(lambdas[i], lambdas[j])
                    all_pairs["LL"].append(PairInfo(
                        lambda1=lambdas[i], lambda2=lambdas[j],
                        pair_type="LL",
                        delta_y=dy, delta_phi_val=dphi, delta_r_val=dr,
                        is_short_range=is_short,
                        cos_theta_star=cts,
                    ))

            # Form Lambda-bar-Lambda-bar pairs
            for i in range(len(lambda_bars)):
                for j in range(i + 1, len(lambda_bars)):
                    is_short, dy, dphi, dr = self.classify_pair(
                        lambda_bars[i], lambda_bars[j]
                    )
                    cts = _cos_theta_star(lambda_bars[i], lambda_bars[j])
                    all_pairs["LbarLbar"].append(PairInfo(
                        lambda1=lambda_bars[i], lambda2=lambda_bars[j],
                        pair_type="LbarLbar",
                        delta_y=dy, delta_phi_val=dphi, delta_r_val=dr,
                        is_short_range=is_short,
                        cos_theta_star=cts,
                    ))

        # Store kinematics
        result.lambda_pt = np.array(all_lambda_pt) if all_lambda_pt else np.array([])
        result.lambda_rapidity = np.array(all_lambda_y) if all_lambda_y else np.array([])
        result.multiplicity = np.array(all_mult)

        # Extract spin correlations for each pair type
        for pt in self.PAIR_TYPES:
            pairs = all_pairs[pt]

            # Determine alpha values based on pair type
            if pt == "LLbar":
                a1, a2 = ALPHA_LAMBDA, ALPHA_LAMBDA_BAR
            elif pt == "LL":
                a1, a2 = ALPHA_LAMBDA, ALPHA_LAMBDA
            else:
                a1, a2 = ALPHA_LAMBDA_BAR, ALPHA_LAMBDA_BAR

            # Short-range: all pairs
            short_pairs = [p for p in pairs if p.is_short_range]
            short_cts = np.array([p.cos_theta_star for p in short_pairs])
            result.n_pairs_short[pt] = len(short_cts)
            if len(short_cts) > 10:
                result.cos_theta_short[pt] = short_cts
                result.P_short[pt] = extract_polarization(short_cts, a1, a2)
            else:
                result.cos_theta_short[pt] = short_cts
                result.P_short[pt] = (0.0, 1.0)

            # Signal extraction: same-origin pairs only (Monte Carlo truth)
            # This mimics the STAR two-component signal extraction. For the
            # same-sign control channels (LL, LbarLbar) each vacuum pair
            # yields exactly one Lambda and one Lambda-bar, so f_sig is 0
            # by construction and P is purely combinatorial.
            signal_short = [p for p in short_pairs if _is_same_origin(p)]
            bkg_short = [p for p in short_pairs if not _is_same_origin(p)]
            signal_cts = np.array([p.cos_theta_star for p in signal_short])
            bkg_cts = np.array([p.cos_theta_star for p in bkg_short])
            n_signal = len(signal_cts)
            n_total = len(short_cts)
            f_sig = n_signal / n_total if n_total > 0 else 0
            result.signal_fraction_short[pt] = f_sig

            # Store split distributions for signal extraction plot
            result.cos_theta_short[f"{pt}_signal"] = signal_cts
            result.cos_theta_short[f"{pt}_background"] = bkg_cts

            if n_signal > 10:
                result.P_signal_short[pt] = extract_polarization(
                    signal_cts, a1, a2
                )
            else:
                result.P_signal_short[pt] = (0.0, 1.0)

            # Long-range: all pairs
            long_cts = np.array([
                p.cos_theta_star for p in pairs if not p.is_short_range
            ])
            result.n_pairs_long[pt] = len(long_cts)
            if len(long_cts) > 10:
                result.cos_theta_long[pt] = long_cts
                result.P_long[pt] = extract_polarization(long_cts, a1, a2)
            else:
                result.cos_theta_long[pt] = long_cts
                result.P_long[pt] = (0.0, 1.0)

            # P vs Delta_R (all pair types; same-sign channels are the
            # null controls)
            if len(pairs) > 20:
                dr_values = np.array([p.delta_r_val for p in pairs])
                cts_values = np.array([p.cos_theta_star for p in pairs])

                # Bin in Delta_R
                dr_edges = np.linspace(0, self.dr_max, self.n_dr_bins + 1)
                dr_centers = 0.5 * (dr_edges[:-1] + dr_edges[1:])
                p_values = []
                p_errors = []

                for k in range(len(dr_edges) - 1):
                    mask = (dr_values >= dr_edges[k]) & (dr_values < dr_edges[k + 1])
                    if mask.sum() > 10:
                        P, P_err = extract_polarization(cts_values[mask], a1, a2)
                    else:
                        P, P_err = 0.0, 1.0
                    p_values.append(P)
                    p_errors.append(P_err)

                result.delta_r_bins = dr_centers
                result.P_vs_delta_r[pt] = (np.array(p_values), np.array(p_errors))

                # Signal fraction vs Delta_R
                is_same = np.array([_is_same_origin(p) for p in pairs])
                sf_vals = []
                for k in range(len(dr_edges) - 1):
                    mask = (dr_values >= dr_edges[k]) & (dr_values < dr_edges[k + 1])
                    n_tot = mask.sum()
                    n_sig = (mask & is_same).sum()
                    sf_vals.append(n_sig / n_tot if n_tot > 0 else 0)
                result.signal_fraction_vs_dr[pt] = (dr_centers, np.array(sf_vals))

        return result

    def print_summary(self, result: AnalysisResult) -> str:
        """Generate a human-readable summary of the analysis results."""
        lines = [
            f"={'=' * 60}",
            f"  Vacuum Probe Analysis: {result.collision_type} at √s = {result.sqrt_s} GeV",
            f"={'=' * 60}",
            f"  Events analyzed: {result.n_events:,}",
            f"  Lambda candidates: {len(result.lambda_pt):,}",
            f"  Mean pT: {result.lambda_pt.mean():.3f} GeV/c" if len(result.lambda_pt) > 0 else "",
            "",
            "  Pair counts (short-range / long-range):",
        ]

        for pt in self.PAIR_TYPES:
            n_s = result.n_pairs_short.get(pt, 0)
            n_l = result.n_pairs_long.get(pt, 0)
            lines.append(f"    {pt:>12s}: {n_s:>6d} / {n_l:>6d}")

        lines.append("")
        lines.append("  Spin correlations P_{Lambda1,Lambda2}:")
        lines.append(f"  {'Pair type':>12s} | {'Short-range':>20s} | {'Long-range':>20s}")
        lines.append(f"  {'-' * 12}-+-{'-' * 20}-+-{'-' * 20}")

        for pt in self.PAIR_TYPES:
            p_s, e_s = result.P_short.get(pt, (0, 1))
            p_l, e_l = result.P_long.get(pt, (0, 1))
            lines.append(
                f"  {pt:>12s} | {p_s:>8.3f} ± {e_s:<8.3f} | {p_l:>8.3f} ± {e_l:<8.3f}"
            )

        # Signal extraction results (MC truth, short-range)
        if result.P_signal_short:
            lines.extend([
                "",
                "  Signal extraction (same-origin pairs, short-range):",
            ])
            for pt in self.PAIR_TYPES:
                if pt in result.P_signal_short:
                    p_sig, e_sig = result.P_signal_short[pt]
                    f_sig = result.signal_fraction_short.get(pt, 0)
                    lines.append(
                        f"    {pt:>12s}: f_sig = {f_sig:.3f}   "
                        f"P_signal = {p_sig:+.3f} ± {e_sig:.3f}"
                    )
            lines.append(
                "    (Same-sign LL/LbarLbar are pure-combinatorial controls:"
            )
            lines.append(
                "     each vacuum pair yields one Lambda and one Lambda-bar,"
                " so f_sig = 0.)"
            )

        # Model predictions evaluated at this configuration's feed-down
        # treatment. (The STAR paper quotes SU(6) = 0.096 ± 0.004 and
        # Burkardt-Jaffe = 0.015 ± 0.002 with its own feed-down accounting.)
        p_su6 = expected_correlation_su6(
            self.config.spin.feeddown_fraction,
            self.config.spin.sigma0_depolarization,
        )
        p_bj = expected_correlation_burkardt_jaffe(
            self.config.spin.feeddown_fraction,
        )
        lines.extend([
            "",
            "  Reference values:",
            "    STAR data (LLbar, short): 0.181 ± 0.035 (stat) ± 0.022 (sys)",
            f"    SU(6) model (this config):           {p_su6:.3f}",
            f"    Burkardt-Jaffe model (this config):  {p_bj:.3f}",
            f"={'=' * 60}",
        ])

        return "\n".join(lines)
