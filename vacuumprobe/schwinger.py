"""
Schwinger mechanism for quark-antiquark pair production from the QCD vacuum.

The Schwinger tunneling probability for producing a qq-bar pair from a
chromoelectric flux tube (string) is:

    P ~ exp(-pi * m_perp^2 / kappa)

where m_perp^2 = m_q^2 + pT^2 and kappa is the string tension.

This gives rise to:
- Exponential suppression of heavy quark flavors (s vs u,d; c never)
- Gaussian transverse momentum distribution for produced pairs
(Spin states are assigned downstream by spin.SpinCorrelator.)
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from .config import SchwingerParams
from .particles import (
    CONSTITUENT_MASSES,
    U_QUARK, D_QUARK, S_QUARK, C_QUARK,
    U_ANTIQUARK, D_ANTIQUARK, S_ANTIQUARK, C_ANTIQUARK,
    ParticleData,
)


# Conversion factor: 1 fm = 1 / 0.197327 GeV^-1
FM_TO_GEV_INV = 1.0 / 0.197327  # GeV^-1 per fm
GEV2_PER_FM = 0.197327  # GeV * fm -> natural units


@dataclass
class ProducedPair:
    """A quark-antiquark pair produced via the Schwinger mechanism.

    The antiquark carries -pt_quark (transverse momentum conservation at
    the production vertex). Spin states are assigned downstream by
    SpinCorrelator.generate_vacuum_pair_spins.
    """
    quark: ParticleData
    antiquark: ParticleData
    pt_quark: np.ndarray  # (px, py) of the quark


class SchwingerProducer:
    """Generates quark-antiquark pairs from the QCD vacuum via Schwinger tunneling."""

    # Available flavors and their quarks
    FLAVORS = [
        (U_QUARK, U_ANTIQUARK),
        (D_QUARK, D_ANTIQUARK),
        (S_QUARK, S_ANTIQUARK),
        (C_QUARK, C_ANTIQUARK),
    ]

    def __init__(self, params: SchwingerParams, rng: np.random.Generator):
        self.params = params
        self.rng = rng
        # kappa in GeV^2 from the GeV/fm config value
        self.kappa_gev2 = params.string_tension * GEV2_PER_FM
        # Precompute flavor weights from Schwinger formula
        self._flavor_weights = self._compute_flavor_weights()
        self._flavor_cumulative = np.cumsum(self._flavor_weights)
        self._flavor_cumulative /= self._flavor_cumulative[-1]

    def _schwinger_weight(self, quark_mass: float) -> float:
        """Schwinger tunneling probability for a given quark mass.

        P ~ exp(-pi * m_q^2 / kappa),  kappa in GeV^2.
        """
        return np.exp(-np.pi * quark_mass**2 / self.kappa_gev2)

    def _compute_flavor_weights(self) -> np.ndarray:
        """Compute relative production weights for each flavor.

        Weights come from the Schwinger exponential evaluated at the
        constituent quark masses (bare masses would give almost no
        suppression: exp(-pi 0.095^2/0.197) = 0.87). With the defaults
        this yields s/u ~ 0.30 — the phenomenological/PYTHIA value —
        emerging from kappa rather than being imposed. A configured
        strangeness_suppression overrides the derived s weight; charm is
        always derived (~1e-17, i.e. never produced).
        """
        w_u = self._schwinger_weight(CONSTITUENT_MASSES["u"])
        weights = [
            1.0,
            self._schwinger_weight(CONSTITUENT_MASSES["d"]) / w_u,
            self._schwinger_weight(CONSTITUENT_MASSES["s"]) / w_u,
            self._schwinger_weight(CONSTITUENT_MASSES["c"]) / w_u,
        ]
        if self.params.strangeness_suppression is not None:
            weights[2] = self.params.strangeness_suppression
        return np.array(weights)

    def flavor_ratios(self) -> dict[str, float]:
        """Return relative production rates normalized to u-quark."""
        w = self._flavor_weights
        return {
            "u": w[0] / w[0],
            "d": w[1] / w[0],
            "s": w[2] / w[0],
            "c": w[3] / w[0],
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
        i.e. sigma^2 = kappa / (2*pi) ~ (0.18 GeV)^2 — used when
        pt_sigma is None; the tuned effective value otherwise.
        """
        sigma = self.params.pt_sigma
        if sigma is None:
            sigma = np.sqrt(self.kappa_gev2 / (2.0 * np.pi))
        px = self.rng.normal(0, sigma)
        py = self.rng.normal(0, sigma)
        return np.array([px, py])

    def produce_pair(self) -> ProducedPair:
        """Produce a single qq-bar pair from the vacuum."""
        quark, antiquark = self.select_flavor()
        pt_q = self.generate_transverse_momentum()
        return ProducedPair(
            quark=quark,
            antiquark=antiquark,
            pt_quark=pt_q,
        )

    def production_rate_vs_mass(self, masses: np.ndarray) -> np.ndarray:
        """Compute relative Schwinger production rate as a function of quark mass.

        Useful for visualization of the mass-dependent suppression.
        """
        return np.exp(-np.pi * masses**2 / self.kappa_gev2)
