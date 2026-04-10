"""
Schwinger mechanism for quark-antiquark pair production from the QCD vacuum.

The Schwinger tunneling probability for producing a qq-bar pair from a
chromoelectric flux tube (string) is:

    P ~ exp(-pi * m_perp^2 / kappa)

where m_perp^2 = m_q^2 + pT^2 and kappa is the string tension.

This gives rise to:
- Exponential suppression of heavy quark flavors (s vs u,d)
- Gaussian transverse momentum distribution for produced pairs
- Spin correlations from the tunneling process
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from .config import SchwingerParams
from .particles import (
    U_QUARK, D_QUARK, S_QUARK,
    U_ANTIQUARK, D_ANTIQUARK, S_ANTIQUARK,
    ParticleData,
)


# Conversion factor: 1 fm = 1 / 0.197327 GeV^-1
FM_TO_GEV_INV = 1.0 / 0.197327  # GeV^-1 per fm
GEV2_PER_FM = 0.197327  # GeV * fm -> natural units


@dataclass
class ProducedPair:
    """A quark-antiquark pair produced via the Schwinger mechanism."""
    quark: ParticleData
    antiquark: ParticleData
    pt_quark: np.ndarray     # (px, py) of the quark
    pt_antiquark: np.ndarray  # (px, py) of the antiquark
    spin_correlated: bool    # Whether this pair has vacuum spin correlation
    spin_state: str          # "singlet" or "triplet"


class SchwingerProducer:
    """Generates quark-antiquark pairs from the QCD vacuum via Schwinger tunneling."""

    # Available flavors and their quarks
    FLAVORS = [
        (U_QUARK, U_ANTIQUARK),
        (D_QUARK, D_ANTIQUARK),
        (S_QUARK, S_ANTIQUARK),
    ]

    def __init__(self, params: SchwingerParams, rng: np.random.Generator):
        self.params = params
        self.rng = rng
        # Precompute flavor weights from Schwinger formula
        self._flavor_weights = self._compute_flavor_weights()
        self._flavor_cumulative = np.cumsum(self._flavor_weights)
        self._flavor_cumulative /= self._flavor_cumulative[-1]

    def _schwinger_weight(self, quark_mass: float) -> float:
        """Schwinger tunneling probability for a given quark mass.

        P ~ exp(-pi * m_q^2 / kappa)

        kappa is in GeV^2/fm, convert to GeV^2 * GeV = GeV via fm conversion.
        Effective kappa in GeV^2: kappa * FM_TO_GEV_INV ~ 1.01 GeV/fm * 1fm = 1.01 GeV
        But conventionally kappa ~ 1 GeV/fm and the exponent uses kappa in GeV^2:
        P ~ exp(-pi * m_q^2 / (kappa_GeV2))
        where kappa_GeV2 = string_tension parameter directly.
        """
        kappa = self.params.string_tension  # GeV^2
        return np.exp(-np.pi * quark_mass**2 / kappa)

    def _compute_flavor_weights(self) -> np.ndarray:
        """Compute relative production weights for each flavor.

        Uses the configured strangeness suppression factor rather than
        the pure Schwinger formula with bare quark masses, since the
        effective suppression includes non-perturbative effects not
        captured by the bare mass alone. The PYTHIA default s/u ~ 0.3.
        """
        # u and d are essentially equal (both light)
        weights = [1.0, 1.0, self.params.strangeness_suppression]
        return np.array(weights)

    def flavor_ratios(self) -> dict[str, float]:
        """Return relative production rates normalized to u-quark."""
        w = self._flavor_weights
        return {
            "u": w[0] / w[0],
            "d": w[1] / w[0],
            "s": w[2] / w[0],
        }

    def select_flavor(self) -> tuple[ParticleData, ParticleData]:
        """Select a quark flavor weighted by Schwinger probability."""
        r = self.rng.random()
        for i, cum in enumerate(self._flavor_cumulative):
            if r < cum:
                return self.FLAVORS[i]
        return self.FLAVORS[-1]

    def generate_transverse_momentum(self) -> np.ndarray:
        """Generate transverse momentum for a produced quark.

        The Schwinger mechanism gives a Gaussian pT distribution:
            dP/dpT^2 ~ exp(-pi * pT^2 / kappa)
        which is Gaussian with sigma^2 = kappa / (2*pi).
        """
        sigma = self.params.pt_sigma
        px = self.rng.normal(0, sigma)
        py = self.rng.normal(0, sigma)
        return np.array([px, py])

    def assign_spin_state(self, quark: ParticleData) -> tuple[bool, str]:
        """Determine spin correlation state for a produced pair.

        Virtual qq-bar pairs from the vacuum are produced in a spin-singlet
        state (total S=0, antiparallel spins) due to the vacuum quantum numbers.
        The singlet state is: |singlet> = (|up,down> - |down,up>) / sqrt(2)

        For ss-bar pairs producing Lambda-Lambda-bar, this singlet correlation
        is what generates the observable spin correlation signal.
        """
        is_correlated = self.rng.random() < 1.0  # Always correlated from vacuum
        # Vacuum has J^PC = 0^++, so pairs are produced in singlet state
        spin_state = "singlet"
        return is_correlated, spin_state

    def produce_pair(self) -> ProducedPair:
        """Produce a single qq-bar pair from the vacuum."""
        quark, antiquark = self.select_flavor()
        pt_q = self.generate_transverse_momentum()
        pt_qbar = -pt_q  # Conservation of transverse momentum at vertex
        spin_correlated, spin_state = self.assign_spin_state(quark)
        return ProducedPair(
            quark=quark,
            antiquark=antiquark,
            pt_quark=pt_q,
            pt_antiquark=pt_qbar,
            spin_correlated=spin_correlated,
            spin_state=spin_state,
        )

    def production_rate_vs_mass(self, masses: np.ndarray) -> np.ndarray:
        """Compute relative Schwinger production rate as a function of quark mass.

        Useful for visualization of the mass-dependent suppression.
        """
        kappa = self.params.string_tension
        return np.exp(-np.pi * masses**2 / kappa)
