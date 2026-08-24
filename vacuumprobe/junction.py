"""
Gluon-junction baryon-number transport.

In the baryon-junction picture the baryon number of a proton is carried not
by its three valence quarks but by the Y-shaped gluon junction that ties
them together (Rossi & Veneziano 1977; Kharzeev 1996). STAR's comparison of
net-baryon and net-charge stopping in nuclear collisions supports this:
roughly twice as much baryon number as electric charge is transported to
midrapidity, and the net-baryon rapidity distribution falls exponentially
from the beam with slope alpha_B ~ 0.64 ("Tracking the baryon number with
nuclear collisions", Science 393, 727 (2026), DOI 10.1126/science.ads5962).

This module implements that transport as a per-event afterburner:

- Each incoming beam baryon deposits its baryon number at rapidity
  y = +/-(y_beam - dy) with dy ~ Exp(slope), i.e. dN/d(dy) ~ exp(-slope*dy).
- mode="junction": slope = junction_slope (0.64, the STAR fit). The
  junction hadronizes with SEA quarks, so the stopped baryon is flavor
  democratic: p or n with equal probability, or a Lambda with a strange
  fraction derived from the same Schwinger constituent-mass weights that
  set s/u ~ 0.30 elsewhere in the simulation. Mean stopped charge
  ~ (1 - f_s)/2 ~ 0.44, so net-baryon ~ 2x the net-charge expectation —
  the Science observable.
- mode="quark": slope = quark_slope (schematic, steeper). The stopped
  baryon keeps its valence identity — in pp always a proton — so net
  charge tracks net baryon number one-to-one (B/Q = 1).

The discriminator across beams (STAR's isobar comparison, Ru-96 vs
Zr-96): in quark transport the charge rides with the baryon number, so
the stopped-baryon B/Q equals A/Z of the beam — a neutron-rich beam
stops neutrons in proportion. In junction transport the junction dresses
with an isospin-symmetric sea, so B/Q ~ 2.3 independent of the beam's
Z/A. `BaryonTransport` takes `z_over_a` (= Z/A, 1.0 for pp) and applies
it only in quark mode: the stopped valence baryon is a proton with
probability z_over_a, a neutron otherwise. Junction mode ignores it.

The valence quarks (junction mode) or the junction (quark mode) continue
forward and are outside the midrapidity acceptance; they are not simulated.
Antibaryons are unaffected: transport moves existing baryon number, it does
not create baryon-antibaryon pairs (string breaking does that).
"""

from __future__ import annotations

import math

import numpy as np

from .config import JunctionParams, SchwingerParams
from .kinematics import FourVector
from .particles import CONSTITUENT_MASSES, LAMBDA, NEUTRON, PROTON
from .schwinger import GEV2_PER_FM
from .spin import SpinState
from .string_fragmentation import GeneratedParticle


class BaryonTransport:
    """Transports the beam baryon number to midrapidity per the configured
    mechanism. Consumes RNG only when generating (mode != "off" callers)."""

    def __init__(self, params: JunctionParams,
                 schwinger_params: SchwingerParams, rng: np.random.Generator,
                 *, z_over_a: float = 1.0):
        self.params = params
        self.rng = rng
        # Beam Z/A (1.0 for pp). Used only in mode="quark", where the
        # stopped valence baryon is a proton with probability z_over_a
        # (neutron-rich beams stop neutrons); junction mode ignores it —
        # the sea is isospin-symmetric, so B/Q is flat in Z/A.
        self.z_over_a = z_over_a
        if params.strange_fraction is not None:
            self.strange_fraction = params.strange_fraction
        else:
            # One strange-quark insertion chance against the two light
            # flavors, with the same Schwinger constituent-mass weights that
            # give s/u ~ 0.30: f_s = w_s / (2 + w_s).
            kappa = schwinger_params.string_tension * GEV2_PER_FM
            w_s = math.exp(-math.pi * (CONSTITUENT_MASSES["s"] ** 2
                                       - CONSTITUENT_MASSES["u"] ** 2) / kappa)
            self.strange_fraction = w_s / (2.0 + w_s)

    @property
    def slope(self) -> float:
        if self.params.mode == "junction":
            return self.params.junction_slope
        return self.params.quark_slope

    @staticmethod
    def beam_rapidity(sqrt_s: float) -> float:
        """Rapidity of the incoming proton: cosh(y_beam) = sqrt(s)/(2 m_p)."""
        return math.acosh(max(1.0, sqrt_s / (2.0 * PROTON.mass)))

    def _species(self):
        """Stopped-baryon species and the mechanism's charge accounting.

        Quark mode: the valence identity survives, so the stopped baryon
        mirrors the beam composition — proton with probability z_over_a,
        neutron otherwise (stopped B/Q = A/Z, the isobar discriminator).
        z_over_a == 1.0 (pp) keeps the no-draw always-proton path, so
        existing pp streams are bit-identical. Junction mode is
        Z/A-independent: the sea is isospin-symmetric, so B/Q is flat.
        """
        if self.params.mode == "quark":
            if self.z_over_a < 1.0:
                return (PROTON if self.rng.random() < self.z_over_a
                        else NEUTRON)
            return PROTON  # valence identity survives (pp beams)
        # Junction: sea-democratic hadronization
        if self.rng.random() < self.strange_fraction:
            return LAMBDA
        return PROTON if self.rng.random() < 0.5 else NEUTRON

    def stopped_baryons(self, sqrt_s: float,
                        n_pairs: int = 1) -> list[GeneratedParticle]:
        """The transported beam baryons for one collision.

        Args:
            sqrt_s: nucleon-nucleon center-of-mass energy (GeV).
            n_pairs: number of nucleon-nucleon collisions represented
                (1 for pp; the simulated n_coll for heavy ion).

        Returns one baryon per incoming beam nucleon (2 per pair), placed at
        y = sign * (y_beam - dy), dy ~ Exp(slope) truncated to the physical
        rapidity range.
        """
        if self.params.mode == "off":
            return []
        y_beam = self.beam_rapidity(sqrt_s)
        slope = self.slope
        out = []
        for _ in range(n_pairs):
            for sign in (+1.0, -1.0):
                dy = self.rng.exponential(1.0 / slope)
                while dy > 2.0 * y_beam:  # keep y inside [-y_beam, y_beam]
                    dy = self.rng.exponential(1.0 / slope)
                y = sign * (y_beam - dy)
                species = self._species()
                px, py = self.rng.normal(0.0, self.params.pt_sigma, 2)
                pt = math.hypot(px, py)
                phi = math.atan2(py, px)
                mom = FourVector.from_pt_rapidity_phi_mass(
                    pt, y, phi, species.mass)
                out.append(GeneratedParticle(
                    particle_data=species,
                    momentum=mom,
                    spin=SpinState.unpolarized(),
                    is_primary=True,
                    origin_pair=None,
                    is_beam_remnant=True,
                ))
        return out


def net_quantum_numbers(particles, y_max: float | None = None,
                        baryons_only: bool = False):
    """(net baryon number, net electric charge) in |y| < y_max (or all).

    baryons_only counts only |B| = 1 particles — the net charge carried by
    the net-baryon sector. String-produced baryon-antibaryon pairs cancel
    exactly in both B and Q, so with baryons_only=True the net quantities
    isolate the transported beam baryon number with zero combinatorial
    noise. (Full-event net charge is noisy in this simplified generator:
    string mesons are drawn per break without event-by-event charge
    conservation, a model simplification real detectors don't have.)
    """
    net_b = 0.0
    net_q = 0.0
    for p in particles:
        if baryons_only and p.particle_data.baryon_number == 0:
            continue
        if y_max is not None and abs(p.momentum.rapidity) >= y_max:
            continue
        net_b += p.particle_data.baryon_number
        net_q += p.particle_data.charge
    return net_b, net_q
