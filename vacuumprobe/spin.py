"""
Spin physics: spin states, correlations, and transfer to hadrons.

Implements:
- Spin-1/2 polarization-vector formalism
- Vacuum qq-bar aligned (spin-triplet) pair state
- SU(6) quark model spin transfer: s-quark -> Lambda
- Spin decoherence as a function of pair separation
- Feed-down depolarization from Sigma0 -> Lambda + gamma
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from .config import PairSpinHypothesis, SpinParams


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
        correlated (parallel) spins. This spin-aligned production arises
        from the topological structure of the QCD vacuum (instantons) and
        the chromoelectric field configuration during string breaking.

        The pair_spin_hypothesis config selects the scenario: a random
        quantization axis is chosen and both particles get the SAME
        direction (ALIGNED), OPPOSITE directions (SINGLET), or no
        polarization at all (UNCORRELATED).
        """
        hyp = self.params.pair_spin_hypothesis
        if (hyp == PairSpinHypothesis.UNCORRELATED or
                self.rng.random() > self.params.vacuum_spin_correlation):
            return SpinState.unpolarized(), SpinState.unpolarized()

        # Choose random axis for the spin correlation
        axis = SpinState.random_direction(self.rng)
        quark_spin = SpinState(axis.px, axis.py, axis.pz)
        if hyp == PairSpinHypothesis.SINGLET:
            antiquark_spin = SpinState(-axis.px, -axis.py, -axis.pz)
        else:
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

    def apply_sigma0_depolarization(self, lambda_spin: SpinState) -> SpinState:
        """Apply per-instance Sigma0-chain spin transfer.

        The incoming spin is the full s-quark polarization; for a Lambda
        that actually came from Sigma0 feed-down the net transfer is the
        SU(6) s-in-Sigma0 coefficient (-1/3) times the Sigma0 -> Lambda
        gamma M1 transfer (-1/3), i.e. sigma0_depolarization = +1/9.
        Applied per feed-down Lambda (Monte Carlo form) — the ensemble
        average over the feed-down fraction is what
        `expected_correlation_su6` encodes analytically.
        """
        depol = self.params.sigma0_depolarization
        return SpinState(
            depol * lambda_spin.px,
            depol * lambda_spin.py,
            depol * lambda_spin.pz,
        )

    def apply_pair_decoherence(
        self,
        spin1: SpinState,
        spin2: SpinState,
        delta_r: float,
    ) -> tuple[SpinState, SpinState]:
        """Apply quantum decoherence based on the pair angular separation.

        The pair correlation is modeled to degrade as
            P(Delta_R) = P_0 * exp(-Delta_R^2 / (2 * scale^2))
        Because the pair correlation is proportional to the product
        P1 . P2, each spin is scaled by sqrt(D) so the PAIR carries
        exactly one factor of D (scaling both by D would square it).
        """
        scale = self.params.decoherence_scale
        factor = np.exp(-delta_r**2 / (2.0 * scale**2))
        sq = np.sqrt(factor)
        return (
            SpinState(sq * spin1.px, sq * spin1.py, sq * spin1.pz),
            SpinState(sq * spin2.px, sq * spin2.py, sq * spin2.pz),
        )

def expected_correlation_su6(feeddown_fraction: float = 0.25,
                             sigma0_depol: float = 1.0/9.0) -> float:
    """Theoretical prediction for P_{Lambda,Lambda-bar} in the SU(6) model.

    Primary Lambda pairs from vacuum ss-bar aligned (triplet) state: P = 1/3
    After feed-down dilution: P = (f_prim + f_feed*depol)^2 * 1/3
    with depol = +1/9 (the s -> Sigma0 -> Lambda chain).

    Note: the STAR paper quotes SU(6) = 0.096 +/- 0.004 with its own
    feed-down accounting; this formula evaluates to ~0.015 at the
    paper's f_fd = 0.89 and to ~0.20 at this simulation's default.
    """
    f_eff = (1 - feeddown_fraction) + feeddown_fraction * sigma0_depol
    return f_eff**2 * (1.0 / 3.0)


def expected_correlation_burkardt_jaffe(feeddown_fraction: float = 0.25,
                                        sigma0_depol: float = 1.0/9.0) -> float:
    """Burkardt-Jaffe model prediction.

    In this model, the s-quark polarization transfer to Lambda is reduced.
    The paper reports P_{BJ} = 0.015 +/- 0.002 (its own feed-down accounting).
    """
    # BJ model gives reduced spin transfer ~0.21 instead of 1.0
    bj_transfer = 0.21
    f_eff = (1 - feeddown_fraction) + feeddown_fraction * sigma0_depol
    return f_eff**2 * bj_transfer**2 * (1.0 / 3.0)
