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


@dataclass
class SchwingerParams:
    """Parameters for the Schwinger pair production mechanism."""
    string_tension: float = 0.2  # GeV^2/fm (kappa)
    # Converted: 0.2 GeV^2/fm * (1 fm / 0.197 GeV^-1) ~ 1.01 GeV/fm
    strangeness_suppression: float = 0.3  # P(ss-bar) / P(uu-bar)
    diquark_suppression: float = 0.1  # P(qq) / P(q)
    pt_sigma: float = 0.32  # GeV, Gaussian sigma for transverse momentum


@dataclass
class LundParams:
    """Parameters for the Lund string fragmentation function."""
    a: float = 0.68  # (1-z)^a suppression
    b: float = 0.98  # GeV^-2, exp(-b*mT^2/z) suppression


@dataclass
class SpinParams:
    """Parameters controlling spin correlation physics."""
    # Fraction of ss-bar pairs produced in spin-correlated state
    vacuum_spin_correlation: float = 1.0  # 1.0 = fully correlated (singlet)
    # SU(6) spin transfer: s-quark carries all Lambda spin
    su6_transfer: float = 1.0
    # Decoherence scale in Delta_R
    decoherence_scale: float = 0.8  # correlation ~ exp(-DR^2 / scale^2)
    # Feed-down fraction: fraction of Lambdas from Sigma0 decay
    feeddown_fraction: float = 0.89  # ~89% from Sigma0 in pp
    # Sigma0 spin transfer to Lambda (depolarization factor)
    sigma0_depolarization: float = 1.0 / 3.0


@dataclass
class AnalysisCuts:
    """Kinematic selection cuts matching STAR analysis."""
    pt_min: float = 0.5   # GeV/c
    pt_max: float = 5.0   # GeV/c
    rapidity_max: float = 1.0  # |y| < 1
    # Short-range pair definition
    short_range_dy: float = 0.5     # |Delta_y| < 0.5
    short_range_dphi: float = 1.047  # |Delta_phi| < pi/3 ~ 1.047
    # Long-range boundaries
    long_range_dy: float = 2.0
    long_range_dphi: float = 3.14159


@dataclass
class HeavyIonParams:
    """Parameters specific to heavy-ion collisions."""
    nucleon_number_A: int = 197  # Gold
    nucleon_number_B: int = 197
    impact_parameter_max: float = 14.0  # fm
    # Global polarization from vorticity (Lambda polarization in %)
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
    spin: SpinParams = field(default_factory=SpinParams)
    cuts: AnalysisCuts = field(default_factory=AnalysisCuts)
    heavy_ion: HeavyIonParams = field(default_factory=HeavyIonParams)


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
        spin=SpinParams(feeddown_fraction=0.70),  # less feed-down in e+e-
    )
