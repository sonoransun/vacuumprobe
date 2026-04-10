"""
Spin physics: spin states, correlations, and transfer to hadrons.

Implements:
- Spin-1/2 density matrix formalism
- Vacuum qq-bar spin singlet state
- SU(6) quark model spin transfer: s-quark -> Lambda
- Spin decoherence as a function of pair separation
- Feed-down depolarization from Sigma0 -> Lambda + gamma
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from .config import SpinParams


@dataclass
class SpinState:
    """Spin state of a spin-1/2 particle along a quantization axis.

    Represented as a polarization vector P in [-1, 1] along each axis.
    P = +1: spin up, P = -1: spin down, P = 0: unpolarized.
    """
    px: float = 0.0  # Polarization along x
    py: float = 0.0  # Polarization along y
    pz: float = 0.0  # Polarization along z (default quantization axis)

    @property
    def polarization_magnitude(self) -> float:
        return np.sqrt(self.px**2 + self.py**2 + self.pz**2)

    @property
    def polarization_vector(self) -> np.ndarray:
        return np.array([self.px, self.py, self.pz])

    @classmethod
    def unpolarized(cls) -> SpinState:
        return cls(0.0, 0.0, 0.0)

    @classmethod
    def random_direction(cls, rng: np.random.Generator) -> SpinState:
        """Generate a spin state with random polarization direction."""
        cos_theta = 2.0 * rng.random() - 1.0
        sin_theta = np.sqrt(1.0 - cos_theta**2)
        phi = 2.0 * np.pi * rng.random()
        return cls(
            sin_theta * np.cos(phi),
            sin_theta * np.sin(phi),
            cos_theta,
        )


class SpinCorrelator:
    """Manages spin correlations from vacuum pair production through hadronization."""

    def __init__(self, params: SpinParams, rng: np.random.Generator):
        self.params = params
        self.rng = rng

    def generate_vacuum_pair_spins(self) -> tuple[SpinState, SpinState]:
        """Generate spin states for a qq-bar pair from the vacuum.

        The STAR measurement shows that Lambda-Lambda-bar pairs emerge
        with parallel (aligned) spins, indicating the virtual ss-bar pairs
        from the QCD vacuum are produced in a spin-triplet state with
        correlated (parallel) spins.

        This spin-aligned production arises from the topological structure
        of the QCD vacuum (instantons) and the chromoelectric field
        configuration during string breaking.

        We represent this by choosing a random quantization axis and
        assigning the SAME polarization direction to both quark and antiquark.
        """
        if self.rng.random() > self.params.vacuum_spin_correlation:
            return SpinState.unpolarized(), SpinState.unpolarized()

        # Choose random axis for the spin correlation
        axis = SpinState.random_direction(self.rng)
        # Triplet/aligned: parallel spins (same direction)
        quark_spin = SpinState(axis.px, axis.py, axis.pz)
        antiquark_spin = SpinState(axis.px, axis.py, axis.pz)
        return quark_spin, antiquark_spin

    def transfer_to_lambda(self, quark_spin: SpinState) -> SpinState:
        """Transfer strange quark spin to Lambda hyperon spin.

        In the SU(6) quark model, the Lambda wavefunction is:
            |Lambda> = (1/sqrt(2)) * (|ud> - |du>) * |s>

        The u and d quarks couple to spin-0 and isospin-0, so the
        strange quark carries 100% of the Lambda spin.

        Polarization transfer: P_Lambda = su6_transfer * P_s
        """
        f = self.params.su6_transfer
        return SpinState(f * quark_spin.px, f * quark_spin.py, f * quark_spin.pz)

    def apply_feeddown_depolarization(self, lambda_spin: SpinState) -> SpinState:
        """Apply depolarization from feed-down (mainly Sigma0 -> Lambda + gamma).

        About 89% of reconstructed Lambdas come from Sigma0 decay.
        The electromagnetic decay Sigma0 -> Lambda + gamma partially
        depolarizes the Lambda.

        For a primary Lambda (fraction f_primary = 1 - feeddown_fraction):
            P_observed = f_primary * P_primary + f_feeddown * depol * P_primary
        """
        f_primary = 1.0 - self.params.feeddown_fraction
        f_feeddown = self.params.feeddown_fraction
        depol = self.params.sigma0_depolarization

        effective_factor = f_primary + f_feeddown * depol
        return SpinState(
            effective_factor * lambda_spin.px,
            effective_factor * lambda_spin.py,
            effective_factor * lambda_spin.pz,
        )

    def apply_decoherence(self, spin: SpinState, delta_r: float) -> SpinState:
        """Apply quantum decoherence based on pair angular separation.

        The STAR data shows spin correlation vanishes at large separations.
        We model this as Gaussian decoherence:
            P(Delta_R) = P_0 * exp(-Delta_R^2 / (2 * scale^2))
        """
        scale = self.params.decoherence_scale
        factor = np.exp(-delta_r**2 / (2.0 * scale**2))
        return SpinState(
            factor * spin.px,
            factor * spin.py,
            factor * spin.pz,
        )

    def compute_pair_correlation(
        self,
        spin1: SpinState,
        spin2: SpinState,
    ) -> float:
        """Compute the spin correlation P_{Lambda1,Lambda2} for a pair.

        For the angular distribution observable:
            (1/N) dN/d(cos theta*) = (1/2)[1 + alpha1*alpha2*P_{L1L2}*cos(theta*)]

        For perfectly parallel Lambda spins (aligned from vacuum triplet):
            P_{L1L2} = 1/3

        For perfectly antiparallel (singlet):
            P_{L1L2} = -1

        For uncorrelated:
            P_{L1L2} = 0

        The factor 1/3 for parallel spins arises from averaging over
        the random orientation of the common spin axis.
        """
        p1 = spin1.polarization_vector
        p2 = spin2.polarization_vector
        dot = np.dot(p1, p2)
        return dot / 3.0


def expected_correlation_su6(feeddown_fraction: float = 0.89,
                             sigma0_depol: float = 1.0/3.0) -> float:
    """Theoretical prediction for P_{Lambda,Lambda-bar} in the SU(6) model.

    Primary Lambda pairs from vacuum ss-bar singlet: P = 1/3
    After feed-down dilution: P = (f_prim + f_feed*depol)^2 * 1/3

    The STAR paper reports SU(6) prediction: P = 0.096 +/- 0.004
    """
    f_eff = (1 - feeddown_fraction) + feeddown_fraction * sigma0_depol
    return f_eff**2 * (1.0 / 3.0)


def expected_correlation_burkardt_jaffe(feeddown_fraction: float = 0.89) -> float:
    """Burkardt-Jaffe model prediction.

    In this model, the s-quark polarization transfer to Lambda is reduced.
    The paper reports P_{BJ} = 0.015 +/- 0.002.
    """
    # BJ model gives reduced spin transfer ~0.21 instead of 1.0
    bj_transfer = 0.21
    f_eff = (1 - feeddown_fraction) + feeddown_fraction * (1.0/3.0)
    return f_eff**2 * bj_transfer**2 * (1.0 / 3.0)
