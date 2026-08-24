"""
Simulation configuration: physics parameters, kinematic cuts, and presets.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class CollisionType(Enum):
    PP = "pp"
    HEAVY_ION = "heavy_ion"
    EE = "ee"


class PairSpinHypothesis(Enum):
    """Spin state hypothesis for the vacuum qq-bar pair.

    ALIGNED: parallel spins (triplet-like), the STAR-favored scenario;
        pair correlation P = +1/3 after axis averaging.
    SINGLET: antiparallel spins. The QUANTUM singlet gives P = -1
        (perfect anticorrelation, used by the truth-mode observable);
        the classical polarization-vector model realized by physical
        decays can only reach P = -1/3 — the gap between the two is
        itself a Bell-type quantum-vs-classical distinction.
    UNCORRELATED: no spin correlation; P = 0.
    """
    ALIGNED = "aligned"
    SINGLET = "singlet"
    UNCORRELATED = "uncorrelated"


@dataclass
class SchwingerParams:
    """Parameters for the Schwinger pair production mechanism."""
    # String tension kappa in GeV/fm; converted internally to GeV^2 via
    # hbar*c = 0.197 GeV fm, so kappa_GeV2 = 1.0 * 0.197 = 0.197 GeV^2.
    string_tension: float = 1.0
    # P(ss-bar)/P(uu-bar). None (default) derives the flavor weights from
    # the Schwinger exponential exp(-pi m^2 / kappa) with constituent
    # quark masses (giving ~0.30); set a float to override.
    strangeness_suppression: Optional[float] = None
    # Gaussian sigma for the produced quark's transverse momentum (GeV).
    # None derives sqrt(kappa / 2 pi) ~ 0.18; the default 0.32 is kept as
    # an effective (tuned) value.
    pt_sigma: Optional[float] = 0.32


@dataclass
class LundParams:
    """Parameters for the Lund string fragmentation function."""
    a: float = 0.68  # (1-z)^a suppression
    b: float = 0.98  # GeV^-2, exp(-b*mT^2/z) suppression


@dataclass
class FragmentationParams:
    """Parameters for string breaking and baryon-pair kinematics.

    diquark_prob is larger than PYTHIA's ~0.09 diquark suppression because
    this simplified string model has fewer breaks per string than the full
    Lund model.
    """
    diquark_prob: float = 0.15  # P(baryon pair) per string break
    strange_baryon_prob: float = 0.45  # P(Lambda/Sigma vs proton) when diquark fires
    pair_mass_excess_scale: float = 0.15  # GeV, Exp scale of pair mass above threshold
    # Common transverse boost of the pair system (per component). Large
    # relative to the ~0.4 GeV back-to-back CM momentum so same-origin
    # pairs come out collimated; the main lever for the short-range
    # signal fraction.
    pair_pt_sigma: float = 1.6  # GeV
    pair_rapidity_width: float = 0.5  # width of the pair-system rapidity


@dataclass
class SpinParams:
    """Parameters controlling spin correlation physics."""
    # "physical": decay each Lambda via two_body_decay_polarized and build
    #   cos(theta*) from the daughter (anti)proton directions boosted to the
    #   parent rest frames (each Lambda decays exactly once).
    # "truth": sample cos(theta*) directly from the analytic pair
    #   distribution given the truth-level correlation (fast path). The two
    #   modes sample identical distributions for ALIGNED/UNCORRELATED; for
    #   the quantum SINGLET only truth mode reaches P = -1 (classical
    #   independent decays bottom out at -1/3 — see PairSpinHypothesis).
    decay_mode: str = "physical"
    # Spin-state hypothesis for the vacuum pair (aligned/singlet/uncorrelated)
    pair_spin_hypothesis: PairSpinHypothesis = PairSpinHypothesis.ALIGNED
    # Fraction of ss-bar pairs produced in spin-correlated state
    vacuum_spin_correlation: float = 1.0  # 1.0 = fully correlated
    # SU(6) spin transfer: s-quark carries all Lambda spin
    su6_transfer: float = 1.0
    # Decoherence scale in Delta_R: pair correlation ~ exp(-DR^2 / 2*scale^2)
    decoherence_scale: float = 0.8
    # Apply the Gaussian decoherence to the pair spins at generation time.
    # Disable for "maximum information" runs (e.g. the studies replay engine).
    apply_decoherence_at_generation: bool = True
    # Feed-down fraction: fraction of reconstructed Lambdas from Sigma0 decay.
    # Sigma0/Lambda ~ 1/3 in production gives f_fd ~ 0.25. (The STAR paper's
    # 89% figure uses a different accounting; note that f_fd = 0.89 caps the
    # pair correlation at ((1-0.89) + 0.89/9)^2 / 3 = 0.015 in this model,
    # which would make the measured 0.181 unreachable.)
    feeddown_fraction: float = 0.25
    # Net spin transfer for a feed-down Lambda relative to the s-quark
    # polarization: in SU(6) the s-quark carries -1/3 of the Sigma0 spin,
    # and the M1 decay Sigma0 -> Lambda gamma transfers -1/3 of the Sigma0
    # polarization to the Lambda, so the full chain is (-1/3)(-1/3) = +1/9.
    sigma0_depolarization: float = 1.0 / 9.0

    def __post_init__(self):
        if self.decay_mode not in ("physical", "truth"):
            raise ValueError(
                f"decay_mode must be 'physical' or 'truth', got {self.decay_mode!r}"
            )


@dataclass
class AnalysisCuts:
    """Kinematic selection cuts matching STAR analysis."""
    pt_min: float = 0.5   # GeV/c
    pt_max: float = 5.0   # GeV/c
    rapidity_max: float = 1.0  # |y| < 1
    # Short-range pair definition
    short_range_dy: float = 0.5     # |Delta_y| < 0.5
    short_range_dphi: float = 1.047  # |Delta_phi| < pi/3 ~ 1.047


@dataclass
class JunctionParams:
    """Baryon-number transport to midrapidity (gluon-junction stopping).

    Models the STAR result that baryon number is transported by the
    Y-shaped gluon junction rather than the valence quarks (STAR, "Tracking
    the baryon number with nuclear collisions", Science 393, 727 (2026)).
    OFF by default: no RNG is consumed and every existing result is
    bit-identical. When enabled, each incoming beam baryon deposits its
    baryon number at a rapidity drawn from exp(-slope * dy), dy = distance
    from beam rapidity:

    - mode="junction": the junction stops with the measured slope ~0.64 and
      hadronizes democratically from sea quarks (p/n equally, plus a derived
      strange share -> mean stopped charge ~ 0.44), so the stopped baryon
      number is ~2x what the stopped charge implies — the Science observable.
    - mode="quark": schematic valence-quark transport for contrast — the
      stopped baryon keeps its proton identity (charge +1, B/Q = 1) and
      falls more steeply toward midrapidity.
    """
    mode: str = "off"  # "off" | "junction" | "quark"
    # Exponential rapidity-loss slope alpha_B in dN/d(dy) ~ exp(-alpha_B dy).
    # 0.64 is STAR's fitted net-baryon slope; the quark-transport value is
    # schematic (steeper: valence quarks are harder to stop).
    junction_slope: float = 0.64
    quark_slope: float = 1.4
    # Transverse momentum of the stopped baryon (GeV, Gaussian per component)
    pt_sigma: float = 0.5
    # P(stopped junction baryon is a Lambda). None derives w_s/(2+w_s) from
    # the Schwinger constituent-mass weights (~0.13); a float overrides.
    strange_fraction: Optional[float] = None

    def __post_init__(self):
        if self.mode not in ("off", "junction", "quark"):
            raise ValueError(
                f"junction mode must be 'off', 'junction' or 'quark', "
                f"got {self.mode!r}"
            )


@dataclass
class HeavyIonParams:
    """Parameters specific to heavy-ion collisions."""
    nucleon_number_A: int = 197  # Gold
    # Proton number of the beam. The junction study's isobar discriminator:
    # valence-quark transport predicts stopped B/Q = A/Z of the beam (the
    # charge rides with the baryon number), so BaryonTransport receives
    # z_over_a = Z/A and stops protons with that probability in
    # mode="quark"; junction transport is Z-independent (isospin-symmetric
    # sea), which is what STAR's Ru-96/Zr-96 comparison exploited.
    charge_number_Z: int = 79  # Gold
    nucleon_number_B: int = 197
    impact_parameter_max: float = 14.0  # fm
    # Global polarization from vorticity, as a fraction (0.01 = 1%),
    # normalized so the Lambda-yield-weighted average matches this value
    global_polarization: float = 0.01  # ~1% at 200 GeV Au+Au
    # Number of binary collisions (centrality-dependent, rough average)
    n_coll_central: int = 955


@dataclass
class SimulationConfig:
    """Top-level simulation configuration."""
    collision_type: CollisionType = CollisionType.PP
    sqrt_s: float = 200.0  # GeV
    n_events: int = 10000
    random_seed: Optional[int] = None

    schwinger: SchwingerParams = field(default_factory=SchwingerParams)
    lund: LundParams = field(default_factory=LundParams)
    fragmentation: FragmentationParams = field(default_factory=FragmentationParams)
    spin: SpinParams = field(default_factory=SpinParams)
    cuts: AnalysisCuts = field(default_factory=AnalysisCuts)
    heavy_ion: HeavyIonParams = field(default_factory=HeavyIonParams)
    junction: JunctionParams = field(default_factory=JunctionParams)


# --- Preset configurations ---

def pp_200gev(n_events: int = 10000, seed: Optional[int] = None) -> SimulationConfig:
    """STAR pp at sqrt(s) = 200 GeV."""
    return SimulationConfig(
        collision_type=CollisionType.PP,
        sqrt_s=200.0,
        n_events=n_events,
        random_seed=seed,
    )


def pp_510gev(n_events: int = 10000, seed: Optional[int] = None) -> SimulationConfig:
    """STAR pp at sqrt(s) = 510 GeV."""
    return SimulationConfig(
        collision_type=CollisionType.PP,
        sqrt_s=510.0,
        n_events=n_events,
        random_seed=seed,
    )


def auau_200gev(n_events: int = 10000, seed: Optional[int] = None) -> SimulationConfig:
    """STAR Au+Au at sqrt(s_NN) = 200 GeV."""
    return SimulationConfig(
        collision_type=CollisionType.HEAVY_ION,
        sqrt_s=200.0,
        n_events=n_events,
        random_seed=seed,
    )


def ee_91gev(n_events: int = 10000, seed: Optional[int] = None) -> SimulationConfig:
    """LEP e+e- at sqrt(s) = 91 GeV (Z pole)."""
    return SimulationConfig(
        collision_type=CollisionType.EE,
        sqrt_s=91.2,
        n_events=n_events,
        random_seed=seed,
    )
