"""
Shared infrastructure for exploratory studies.

The central trick is the replay/reweight engine: every spin-side parameter
(pair spin hypothesis, vacuum_spin_correlation, feeddown_fraction,
sigma0_depolarization, decoherence_scale) has zero effect on kinematics —
spins ride along on GeneratedParticle.spin and never feed back into
momenta. So ONE "maximum information" base run (no feed-down, no
generation-side decoherence, aligned unit spins) is generated and reduced
to per-pair truth arrays, after which every parameter point is a
closed-form vectorized recomputation costing milliseconds instead of a
full re-simulation:

    P_i = h(hypothesis) * f1_i * f2_i * D(Delta_R_i; sigma) * c_i

with f the per-particle feed-down redraw, D the Gaussian decoherence and
c the Bernoulli(vacuum_spin_correlation) draw. Kinematic parameters
(sqrt_s, n_coll, string tension, cuts) still require regeneration — use
run_system for those sweeps.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

from .. import __version__
from ..analysis import AnalysisResult, SpinCorrelationAnalyzer
from ..collisions import CollisionSimulator
from ..config import (
    CollisionType, PairSpinHypothesis, SimulationConfig, SpinParams,
)
from ..observables import extract_polarization
from ..particles import ALPHA_LAMBDA, ALPHA_LAMBDA_BAR
from ..visualization import _FONT, _LEGEND_KW, _style_ax, _save

# STAR reference: 0.181 +/- 0.035 (stat) +/- 0.022 (sys); errors combined
# in quadrature for bands.
STAR_P = 0.181
STAR_ERR = float(np.hypot(0.035, 0.022))

ALPHA_PROD = ALPHA_LAMBDA * ALPHA_LAMBDA_BAR

HYP_COLORS = {
    PairSpinHypothesis.ALIGNED: "#2a78d6",       # series blue (plotstyle s1)
    PairSpinHypothesis.SINGLET: "#e87ba4",       # series magenta (plotstyle s5)
    PairSpinHypothesis.UNCORRELATED: "#848c9e",  # muted ink
}
HYP_LABELS = {
    PairSpinHypothesis.ALIGNED: "aligned (triplet)",
    PairSpinHypothesis.SINGLET: "singlet",
    PairSpinHypothesis.UNCORRELATED: "uncorrelated",
}


@dataclasses.dataclass
class PairArrays:
    """Truth-level arrays for all cut-passing LLbar pairs of a base run."""
    i1: np.ndarray          # int, index of the Lambda in the particle table
    i2: np.ndarray          # int, index of the Lambda-bar
    dot12: np.ndarray       # float, spin-axis dot product from the base run
    same_origin: np.ndarray  # bool
    delta_r: np.ndarray     # float
    is_short: np.ndarray    # bool
    n_particles: int        # size of the particle table
    n_events: int
    seed: int

    @property
    def n_pairs(self) -> int:
        return len(self.i1)


def base_config(n_events: int, seed: int) -> SimulationConfig:
    """The maximum-information pp 200 GeV configuration for replay.

    Feed-down, decoherence and decay sampling are all disabled/deferred so
    the stored spin axes remain exact unit vectors; those effects are
    reintroduced analytically per parameter point by replay_correlations.
    """
    return SimulationConfig(
        collision_type=CollisionType.PP,
        sqrt_s=200.0,
        n_events=n_events,
        random_seed=seed,
        spin=SpinParams(
            decay_mode="truth",
            feeddown_fraction=0.0,
            apply_decoherence_at_generation=False,
            vacuum_spin_correlation=1.0,
            pair_spin_hypothesis=PairSpinHypothesis.ALIGNED,
        ),
    )


_BASE_CACHE: dict[tuple[int, int], PairArrays] = {}


def get_pair_arrays(n_events: int, seed: int,
                    progress: bool = True) -> PairArrays:
    """Generate (or fetch cached) base run and reduce to PairArrays."""
    key = (n_events, seed)
    if key in _BASE_CACHE:
        return _BASE_CACHE[key]

    cfg = base_config(n_events, seed)
    sim = CollisionSimulator(cfg)

    cb = None
    if progress:
        def cb(cur, tot):
            print(f"    base run: {100 * cur / tot:5.1f}%", end="\r")
    events = sim.generate_events(progress_callback=cb)
    if progress:
        print()

    analyzer = SpinCorrelationAnalyzer(cfg)

    i1s, i2s, dots, sames, drs, shorts = [], [], [], [], [], []
    n_particles = 0
    for event in events:
        lams = [p for p in event.lambdas if analyzer.passes_cuts(p)]
        lbars = [p for p in event.lambda_bars if analyzer.passes_cuts(p)]
        base = n_particles
        idx = {}
        for k, p in enumerate(lams + lbars):
            idx[id(p)] = base + k
        n_particles += len(lams) + len(lbars)

        for lam in lams:
            for lbar in lbars:
                is_short, _dy, _dphi, dr = analyzer.classify_pair(lam, lbar)
                s1 = lam.spin.polarization_vector
                s2 = lbar.spin.polarization_vector
                i1s.append(idx[id(lam)])
                i2s.append(idx[id(lbar)])
                dots.append(float(np.dot(s1, s2)))
                sames.append(lam.origin_pair is not None and
                             lam.origin_pair == lbar.origin_pair)
                drs.append(dr)
                shorts.append(is_short)

    pa = PairArrays(
        i1=np.array(i1s, dtype=np.int64),
        i2=np.array(i2s, dtype=np.int64),
        dot12=np.array(dots),
        same_origin=np.array(sames, dtype=bool),
        delta_r=np.array(drs),
        is_short=np.array(shorts, dtype=bool),
        n_particles=n_particles,
        n_events=n_events,
        seed=seed,
    )
    _BASE_CACHE[key] = pa
    return pa


def hypothesis_factor(hypothesis: PairSpinHypothesis,
                      quantum: bool = True) -> float:
    """Same-origin pair correlation for unit spins under a hypothesis.

    quantum=False gives the classical polarization-vector value for the
    singlet (-1/3) instead of the quantum -1.
    """
    if hypothesis == PairSpinHypothesis.ALIGNED:
        return 1.0 / 3.0
    if hypothesis == PairSpinHypothesis.SINGLET:
        return -1.0 if quantum else -1.0 / 3.0
    return 0.0


_SPIN_DEFAULTS = SpinParams()


def replay_correlations(
    pa: PairArrays,
    rng: np.random.Generator,
    hypothesis: PairSpinHypothesis = PairSpinHypothesis.ALIGNED,
    feeddown_fraction: float = _SPIN_DEFAULTS.feeddown_fraction,
    sigma0_depolarization: float = _SPIN_DEFAULTS.sigma0_depolarization,
    vacuum_spin_correlation: float = _SPIN_DEFAULTS.vacuum_spin_correlation,
    decoherence_scale: Optional[float] = _SPIN_DEFAULTS.decoherence_scale,
    quantum_singlet: bool = True,
) -> np.ndarray:
    """Closed-form per-pair correlation under the given parameters.

    Feed-down is redrawn per PARTICLE (a Lambda appearing in many pairs
    gets one draw), correlation loss per same-origin pair, decoherence
    from the recorded Delta_R. Cross-origin pairs keep their (random,
    mean-zero) axis dot product scaled by the feed-down factors.

    Approximation note: for CROSS-ORIGIN pairs the full simulation would
    also attenuate each spin by sqrt(D) of its OWN pair's separation and
    zero a (1 - vacuum_spin_correlation) fraction of parents; both
    effects are mean-zero for the background and are omitted here, so
    scan centroids are exact but the per-pair background variance is
    slightly larger than a genuine re-simulation's.
    """
    # Per-particle feed-down factor
    f_particle = np.where(
        rng.random(pa.n_particles) < feeddown_fraction,
        sigma0_depolarization, 1.0,
    )
    f12 = f_particle[pa.i1] * f_particle[pa.i2]

    decoh = (np.exp(-pa.delta_r**2 / (2.0 * decoherence_scale**2))
             if decoherence_scale is not None else np.ones(pa.n_pairs))

    h = hypothesis_factor(hypothesis, quantum=quantum_singlet)
    correlated = rng.random(pa.n_pairs) < vacuum_spin_correlation

    same = pa.same_origin
    P = np.zeros(pa.n_pairs)
    # Same-origin pairs: the hypothesis value, diluted
    P[same] = h * f12[same] * decoh[same] * correlated[same]
    # Cross-origin: random relative axes (mean 0); vanish if unpolarized
    if hypothesis != PairSpinHypothesis.UNCORRELATED:
        P[~same] = pa.dot12[~same] / 3.0 * f12[~same]
    return P


def sample_costheta_from_P(P: np.ndarray, rng: np.random.Generator,
                           oversample: int = 1) -> np.ndarray:
    """Vectorized inverse-CDF sampling of cos(theta*) given per-pair P.

    pdf f(x) = 0.5 (1 + a x) with a = alpha1*alpha2*P; the CDF quadratic
    is inverted analytically. oversample=K draws K values per pair — a
    variance-reduction device that shrinks decay-sampling noise toward
    the per-pair spin-variance floor (label plots accordingly).
    """
    a = ALPHA_PROD * np.repeat(P, oversample)
    u = rng.random(a.size)
    lin = 2.0 * u - 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        disc = np.sqrt(np.maximum(0.25 - a * (0.5 - 0.25 * a - u), 0.0))
        quad = (-0.5 + disc) / (0.5 * a)
    x = np.where(np.abs(a) < 1e-9, lin, quad)
    return np.clip(x, -1.0, 1.0)


def fit_from_P(P: np.ndarray, rng: np.random.Generator,
               oversample: int = 1) -> tuple[float, float]:
    """Experimental-realism estimator: sample cos(theta*), then fit."""
    if len(P) == 0:
        return 0.0, 1.0
    cts = sample_costheta_from_P(P, rng, oversample)
    return extract_polarization(cts, ALPHA_LAMBDA, ALPHA_LAMBDA_BAR)


def truth_estimate(P: np.ndarray) -> tuple[float, float]:
    """Truth estimator: mean of the per-pair correlations, with SEM."""
    if len(P) == 0:
        return 0.0, 1.0
    return float(P.mean()), float(P.std() / np.sqrt(len(P)))


def run_system(config: SimulationConfig, dr_max: float = 3.0,
               n_dr_bins: int = 6, progress: bool = False) -> AnalysisResult:
    """Full generate + analyze for regeneration-based sweeps."""
    sim = CollisionSimulator(config)
    cb = None
    if progress:
        def cb(cur, tot):
            print(f"    generating: {100 * cur / tot:5.1f}%", end="\r")
    events = sim.generate_events(progress_callback=cb)
    if progress:
        print()
    analyzer = SpinCorrelationAnalyzer(config, dr_max=dr_max,
                                       n_dr_bins=n_dr_bins)
    return analyzer.analyze_events(events)


def _jsonify(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, PairSpinHypothesis):
        return obj.value
    return obj


def save_study(name: str, fig, payload: dict, output_dir: Path) -> None:
    """Write <output_dir>/studies/<name>.png and .json."""
    studies_dir = Path(output_dir) / "studies"
    studies_dir.mkdir(parents=True, exist_ok=True)
    _save(fig, studies_dir / f"{name}.png")
    plt.close(fig)

    record = {
        "study": name,
        "package": "vacuumprobe",
        "version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    record.update(_jsonify(payload))
    with open(studies_dir / f"{name}.json", "w") as f:
        json.dump(record, f, indent=2)
    print(f"  studies/{name}.png  studies/{name}.json")
