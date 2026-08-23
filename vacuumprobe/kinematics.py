"""
Relativistic kinematics: four-vectors, Lorentz boosts, and decay mechanics.

All energies/momenta in GeV, using natural units (c=1).
Convention: (E, px, py, pz) with metric (+,-,-,-).
"""

from __future__ import annotations

import math

import numpy as np
from dataclasses import dataclass


@dataclass(slots=True)
class FourVector:
    """A Lorentz four-vector (E, px, py, pz)."""
    e: float
    px: float
    py: float
    pz: float

    @classmethod
    def from_mass_and_momentum(cls, mass: float, px: float, py: float, pz: float) -> FourVector:
        e = math.sqrt(mass**2 + px**2 + py**2 + pz**2)
        return cls(e, px, py, pz)

    @classmethod
    def from_pt_rapidity_phi_mass(cls, pt: float, y: float, phi: float, mass: float) -> FourVector:
        px = pt * math.cos(phi)
        py = pt * math.sin(phi)
        mt = math.sqrt(mass**2 + pt**2)
        pz = mt * math.sinh(y)
        e = mt * math.cosh(y)
        return cls(e, px, py, pz)

    @property
    def p3(self) -> np.ndarray:
        return np.array([self.px, self.py, self.pz])

    @property
    def p_mag(self) -> float:
        return math.sqrt(self.px**2 + self.py**2 + self.pz**2)

    @property
    def pt(self) -> float:
        return math.sqrt(self.px**2 + self.py**2)

    @property
    def mass(self) -> float:
        m2 = self.e**2 - self.px**2 - self.py**2 - self.pz**2
        return math.sqrt(max(m2, 0.0))

    @property
    def rapidity(self) -> float:
        if self.e <= abs(self.pz):
            # cap at large value
            return 10.0 if self.pz > 0 else -10.0 if self.pz < 0 else 0.0
        return 0.5 * math.log((self.e + self.pz) / (self.e - self.pz))

    @property
    def pseudorapidity(self) -> float:
        p = self.p_mag
        if p <= abs(self.pz):
            return 10.0 if self.pz > 0 else -10.0 if self.pz < 0 else 0.0
        return 0.5 * math.log((p + self.pz) / (p - self.pz))

    @property
    def phi(self) -> float:
        return math.atan2(self.py, self.px)

    @property
    def mt(self) -> float:
        """Transverse mass."""
        return math.sqrt(self.e**2 - self.pz**2)

    def __add__(self, other: FourVector) -> FourVector:
        return FourVector(
            self.e + other.e, self.px + other.px,
            self.py + other.py, self.pz + other.pz,
        )

    def __sub__(self, other: FourVector) -> FourVector:
        return FourVector(
            self.e - other.e, self.px - other.px,
            self.py - other.py, self.pz - other.pz,
        )

    def __mul__(self, scalar: float) -> FourVector:
        return FourVector(self.e * scalar, self.px * scalar,
                          self.py * scalar, self.pz * scalar)

    def __rmul__(self, scalar: float) -> FourVector:
        return self.__mul__(scalar)

    def dot(self, other: FourVector) -> float:
        """Minkowski inner product."""
        return self.e * other.e - self.px * other.px - self.py * other.py - self.pz * other.pz

    def invariant_mass_with(self, other: FourVector) -> float:
        total = self + other
        return total.mass

    def beta_vector(self) -> np.ndarray:
        """Velocity vector beta = p/E."""
        return self.p3 / self.e

    def boost(self, beta: np.ndarray) -> FourVector:
        """Lorentz boost by velocity vector beta = (bx, by, bz).

        Boosts FROM the frame moving with velocity beta INTO the lab frame.
        To go to the rest frame of a particle, pass -particle.beta_vector().
        """
        # beta/p3 stay ndarrays: the formulas below must keep the exact
        # float operation order of the array expressions.
        b2 = np.dot(beta, beta)
        if b2 < 1e-20:
            return FourVector(self.e, self.px, self.py, self.pz)
        gamma = 1.0 / math.sqrt(1.0 - b2)
        p3 = self.p3
        bdotp = np.dot(beta, p3)
        e_new = gamma * (self.e + bdotp)
        p_new = p3 + beta * (gamma * self.e + (gamma - 1.0) * bdotp / b2)
        return FourVector(e_new, p_new[0], p_new[1], p_new[2])

    def boost_to_rest_frame_of(self, parent: FourVector) -> FourVector:
        """Boost this four-vector into the rest frame of 'parent'."""
        return self.boost(-parent.beta_vector())


def two_body_decay(parent_mass: float, m1: float, m2: float,
                   rng: np.random.Generator) -> tuple[FourVector, FourVector]:
    """Isotropic two-body decay in the parent rest frame.

    Returns four-vectors of the two daughters in the parent rest frame.
    """
    if parent_mass < m1 + m2:
        raise ValueError(
            f"Parent mass {parent_mass:.4f} < sum of daughter masses {m1 + m2:.4f}"
        )
    # Daughter momentum magnitude in rest frame
    p = math.sqrt(
        (parent_mass**2 - (m1 + m2)**2) * (parent_mass**2 - (m1 - m2)**2)
    ) / (2.0 * parent_mass)

    # Isotropic direction
    cos_theta = 2.0 * rng.random() - 1.0
    sin_theta = math.sqrt(1.0 - cos_theta**2)
    phi = 2.0 * math.pi * rng.random()

    px = p * sin_theta * math.cos(phi)
    py = p * sin_theta * math.sin(phi)
    pz = p * cos_theta

    e1 = math.sqrt(m1**2 + p**2)
    e2 = math.sqrt(m2**2 + p**2)

    return (
        FourVector(e1, px, py, pz),
        FourVector(e2, -px, -py, -pz),
    )


def two_body_decay_polarized(parent_mass: float, m1: float, m2: float,
                             polarization: float, alpha: float,
                             spin_axis: np.ndarray,
                             rng: np.random.Generator) -> tuple[FourVector, FourVector]:
    """Two-body decay with parity-violating angular distribution.

    The daughter 1 (e.g., proton from Lambda decay) is distributed as:
        dN/d(cos theta) ~ 1 + alpha * P * cos(theta)
    where theta is the angle between daughter 1 and the spin axis
    in the parent rest frame.

    Args:
        parent_mass: Mass of the decaying particle.
        m1, m2: Daughter masses.
        polarization: Polarization P along spin_axis (-1 to 1).
        alpha: Weak decay asymmetry parameter.
        spin_axis: Unit vector defining the quantization axis.
        rng: Random number generator.

    Returns:
        Tuple of four-vectors (daughter1, daughter2) in parent rest frame.
    """
    if parent_mass < m1 + m2:
        raise ValueError(
            f"Parent mass {parent_mass:.4f} < sum of daughter masses {m1 + m2:.4f}"
        )
    p = math.sqrt(
        (parent_mass**2 - (m1 + m2)**2) * (parent_mass**2 - (m1 - m2)**2)
    ) / (2.0 * parent_mass)

    # Sample cos(theta) from distribution 1 + alpha*P*cos(theta)
    # using accept-reject
    aP = alpha * polarization
    max_val = 1.0 + abs(aP)
    while True:
        cos_theta = 2.0 * rng.random() - 1.0
        prob = 1.0 + aP * cos_theta
        if rng.random() * max_val < prob:
            break

    sin_theta = math.sqrt(1.0 - cos_theta**2)
    phi = 2.0 * math.pi * rng.random()

    # Direction relative to spin axis
    # Build orthonormal frame with spin_axis as z (inline component
    # arithmetic, bit-identical to np.cross / np.linalg.norm)
    a0, a1, a2 = spin_axis[0], spin_axis[1], spin_axis[2]
    a_norm = math.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
    z0, z1, z2 = a0 / a_norm, a1 / a_norm, a2 / a_norm
    # Find a perpendicular vector
    if abs(z0) < 0.9:
        b0, b1, b2 = 1.0, 0.0, 0.0
    else:
        b0, b1, b2 = 0.0, 1.0, 0.0
    x0 = z1 * b2 - z2 * b1
    x1 = z2 * b0 - z0 * b2
    x2 = z0 * b1 - z1 * b0
    x_norm = math.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
    x0, x1, x2 = x0 / x_norm, x1 / x_norm, x2 / x_norm
    y0 = z1 * x2 - z2 * x1
    y1 = z2 * x0 - z0 * x2
    y2 = z0 * x1 - z1 * x0

    sc = sin_theta * math.cos(phi)
    ss = sin_theta * math.sin(phi)
    px = p * (sc * x0 + ss * y0 + cos_theta * z0)
    py = p * (sc * x1 + ss * y1 + cos_theta * z1)
    pz = p * (sc * x2 + ss * y2 + cos_theta * z2)
    e1 = math.sqrt(m1**2 + p**2)
    e2 = math.sqrt(m2**2 + p**2)

    return (
        FourVector(e1, px, py, pz),
        FourVector(e2, -px, -py, -pz),
    )


def delta_phi(phi1: float, phi2: float) -> float:
    """Azimuthal angle difference, folded into [-pi, pi]."""
    dphi = phi1 - phi2
    while dphi > math.pi:
        dphi -= 2 * math.pi
    while dphi < -math.pi:
        dphi += 2 * math.pi
    return dphi


def delta_r(y1: float, phi1: float, y2: float, phi2: float) -> float:
    """Angular separation in (rapidity, phi) space."""
    dy = y1 - y2
    dphi = delta_phi(phi1, phi2)
    return math.sqrt(dy**2 + dphi**2)
