"""
Particle data: masses, quantum numbers, decay channels, and PDG properties.

All masses in GeV/c^2, lifetimes in seconds.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class DecayChannel:
    """A single decay mode of a particle."""
    daughters: tuple[int, ...]  # PDG IDs of daughter particles
    branching_ratio: float
    alpha: Optional[float] = None  # Weak decay asymmetry parameter


@dataclass(frozen=True)
class ParticleData:
    """Static properties of a particle species."""
    pdg_id: int
    name: str
    mass: float  # GeV/c^2
    spin: float  # In units of hbar (0, 0.5, 1, ...)
    charge: float  # In units of e
    strangeness: int
    baryon_number: int
    lifetime: Optional[float] = None  # seconds; None = stable
    decay_channels: tuple[DecayChannel, ...] = ()

    @property
    def is_antiparticle(self) -> bool:
        return self.pdg_id < 0


# --- Quarks ---

U_QUARK = ParticleData(
    pdg_id=2, name="u", mass=0.0022, spin=0.5,
    charge=2/3, strangeness=0, baryon_number=0,
)
D_QUARK = ParticleData(
    pdg_id=1, name="d", mass=0.0047, spin=0.5,
    charge=-1/3, strangeness=0, baryon_number=0,
)
S_QUARK = ParticleData(
    pdg_id=3, name="s", mass=0.095, spin=0.5,
    charge=-1/3, strangeness=-1, baryon_number=0,
)
U_ANTIQUARK = ParticleData(
    pdg_id=-2, name="u-bar", mass=0.0022, spin=0.5,
    charge=-2/3, strangeness=0, baryon_number=0,
)
D_ANTIQUARK = ParticleData(
    pdg_id=-1, name="d-bar", mass=0.0047, spin=0.5,
    charge=1/3, strangeness=0, baryon_number=0,
)
S_ANTIQUARK = ParticleData(
    pdg_id=-3, name="s-bar", mass=0.095, spin=0.5,
    charge=1/3, strangeness=1, baryon_number=0,
)
C_QUARK = ParticleData(
    pdg_id=4, name="c", mass=1.27, spin=0.5,
    charge=2/3, strangeness=0, baryon_number=0,
)
C_ANTIQUARK = ParticleData(
    pdg_id=-4, name="c-bar", mass=1.27, spin=0.5,
    charge=-2/3, strangeness=0, baryon_number=0,
)

# Effective constituent quark masses (GeV) used in the Schwinger tunneling
# weight. The bare (current) masses above underestimate the effective mass
# in the flux tube; with kappa = 1.0 GeV/fm these values give the
# phenomenological s/u ~ 0.3 suppression (m_s = 0.43 -> s/u = 0.298).
CONSTITUENT_MASSES = {
    "u": 0.33,
    "d": 0.33,
    "s": 0.43,
    "c": 1.60,
}

# --- Leptons ---

ELECTRON = ParticleData(
    pdg_id=11, name="e-", mass=0.000511, spin=0.5,
    charge=-1, strangeness=0, baryon_number=0,
)
POSITRON = ParticleData(
    pdg_id=-11, name="e+", mass=0.000511, spin=0.5,
    charge=1, strangeness=0, baryon_number=0,
)

# --- Mesons ---

PI_PLUS = ParticleData(
    pdg_id=211, name="pi+", mass=0.13957, spin=0,
    charge=1, strangeness=0, baryon_number=0, lifetime=2.6033e-8,
)
PI_MINUS = ParticleData(
    pdg_id=-211, name="pi-", mass=0.13957, spin=0,
    charge=-1, strangeness=0, baryon_number=0, lifetime=2.6033e-8,
)
PI_ZERO = ParticleData(
    pdg_id=111, name="pi0", mass=0.13498, spin=0,
    charge=0, strangeness=0, baryon_number=0, lifetime=8.52e-17,
)
K_PLUS = ParticleData(
    pdg_id=321, name="K+", mass=0.49368, spin=0,
    charge=1, strangeness=1, baryon_number=0, lifetime=1.238e-8,
)
K_MINUS = ParticleData(
    pdg_id=-321, name="K-", mass=0.49368, spin=0,
    charge=-1, strangeness=-1, baryon_number=0, lifetime=1.238e-8,
)
K_ZERO_SHORT = ParticleData(
    pdg_id=310, name="K0_S", mass=0.49761, spin=0,
    charge=0, strangeness=0, baryon_number=0, lifetime=8.954e-11,
)

# --- Baryons ---

PROTON = ParticleData(
    pdg_id=2212, name="p", mass=0.93827, spin=0.5,
    charge=1, strangeness=0, baryon_number=1,
)
ANTIPROTON = ParticleData(
    pdg_id=-2212, name="p-bar", mass=0.93827, spin=0.5,
    charge=-1, strangeness=0, baryon_number=-1,
)
NEUTRON = ParticleData(
    pdg_id=2112, name="n", mass=0.93957, spin=0.5,
    charge=0, strangeness=0, baryon_number=1, lifetime=879.4,
)
ANTINEUTRON = ParticleData(
    pdg_id=-2112, name="n-bar", mass=0.93957, spin=0.5,
    charge=0, strangeness=0, baryon_number=-1, lifetime=879.4,
)

# Lambda: uds baryon, decays weakly
LAMBDA = ParticleData(
    pdg_id=3122, name="Lambda", mass=1.11568, spin=0.5,
    charge=0, strangeness=-1, baryon_number=1, lifetime=2.632e-10,
    decay_channels=(
        DecayChannel(
            daughters=(2212, -211),  # p + pi-
            branching_ratio=0.639,
            alpha=0.747,  # PDG 2024: alpha_- = 0.747 +/- 0.009
        ),
        DecayChannel(
            daughters=(2112, 111),  # n + pi0
            branching_ratio=0.358,
            alpha=0.693,  # PDG 2024: alpha_0 = +0.693 +/- 0.047
        ),
    ),
)
LAMBDA_BAR = ParticleData(
    pdg_id=-3122, name="Lambda-bar", mass=1.11568, spin=0.5,
    charge=0, strangeness=1, baryon_number=-1, lifetime=2.632e-10,
    decay_channels=(
        DecayChannel(
            daughters=(-2212, 211),  # p-bar + pi+
            branching_ratio=0.639,
            alpha=-0.757,  # PDG 2024: alpha_+ = -0.757 +/- 0.004
        ),
        DecayChannel(
            daughters=(-2112, 111),  # n-bar + pi0 (pi0 is self-conjugate)
            branching_ratio=0.358,
            alpha=-0.693,  # charge conjugate of PDG 2024 alpha_0 = +0.693
        ),
    ),
)

# Weak-decay asymmetry parameters — single source of truth (PDG 2024)
ALPHA_LAMBDA = LAMBDA.decay_channels[0].alpha
ALPHA_LAMBDA_BAR = LAMBDA_BAR.decay_channels[0].alpha

# Sigma0: decays electromagnetically to Lambda + gamma (fast)
SIGMA_ZERO = ParticleData(
    pdg_id=3212, name="Sigma0", mass=1.19264, spin=0.5,
    charge=0, strangeness=-1, baryon_number=1, lifetime=7.4e-20,
    decay_channels=(
        DecayChannel(daughters=(3122, 22), branching_ratio=1.0),
    ),
)
SIGMA_ZERO_BAR = ParticleData(
    pdg_id=-3212, name="Sigma0-bar", mass=1.19264, spin=0.5,
    charge=0, strangeness=1, baryon_number=-1, lifetime=7.4e-20,
    decay_channels=(
        DecayChannel(daughters=(-3122, 22), branching_ratio=1.0),
    ),
)

# --- Gauge bosons ---

PHOTON = ParticleData(
    pdg_id=22, name="gamma", mass=0.0, spin=1,
    charge=0, strangeness=0, baryon_number=0,
)

# --- Particle registry ---

_ALL_PARTICLES = [
    U_QUARK, D_QUARK, S_QUARK, C_QUARK,
    U_ANTIQUARK, D_ANTIQUARK, S_ANTIQUARK, C_ANTIQUARK,
    ELECTRON, POSITRON,
    PI_PLUS, PI_MINUS, PI_ZERO, K_PLUS, K_MINUS, K_ZERO_SHORT,
    PROTON, ANTIPROTON, NEUTRON, ANTINEUTRON,
    LAMBDA, LAMBDA_BAR, SIGMA_ZERO, SIGMA_ZERO_BAR,
    PHOTON,
]

PARTICLE_BY_ID: dict[int, ParticleData] = {p.pdg_id: p for p in _ALL_PARTICLES}
PARTICLE_BY_NAME: dict[str, ParticleData] = {p.name: p for p in _ALL_PARTICLES}


def get_particle(identifier: int | str) -> ParticleData:
    """Look up a particle by PDG ID or name."""
    if isinstance(identifier, int):
        return PARTICLE_BY_ID[identifier]
    return PARTICLE_BY_NAME[identifier]


# Hadron formation table: (quark_content) -> ParticleData
# Simplified: maps sorted quark PDG ID tuples to hadrons
MESON_TABLE: dict[tuple[int, int], ParticleData] = {
    (1, -2): PI_MINUS,    # d u-bar
    (2, -1): PI_PLUS,     # u d-bar
    (3, -2): K_MINUS,     # s u-bar (actually K-, strangeness -1)
    (2, -3): K_PLUS,      # u s-bar
}

BARYON_TABLE: dict[tuple[int, int, int], ParticleData] = {
    (1, 2, 3): LAMBDA,       # uds
    (-1, -2, -3): LAMBDA_BAR,  # u-bar d-bar s-bar
}
