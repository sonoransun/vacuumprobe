"""
Lund string fragmentation model for hadronization.

Implements the core Lund model where a color flux tube (string) between
a quark and antiquark breaks via Schwinger pair production, forming hadrons.

The symmetric Lund fragmentation function is:
    f(z) ~ (1/z) * (1-z)^a * exp(-b * m_perp^2 / z)

where z is the fraction of the string's (E+pz) taken by the hadron,
a and b are tunable parameters, and m_perp is the transverse mass.

Baryon production is handled via the diquark mechanism: the string can
break by producing a diquark-antidiquark pair instead of a quark-antiquark
pair. A diquark + quark then forms a baryon.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional

from .config import LundParams, SchwingerParams, SpinParams
from .kinematics import FourVector
from .particles import (
    ParticleData, LAMBDA, LAMBDA_BAR, SIGMA_ZERO, SIGMA_ZERO_BAR,
    K_PLUS, K_MINUS, K_ZERO_SHORT, PI_PLUS, PI_MINUS, PI_ZERO,
    PROTON, ANTIPROTON, S_QUARK, S_ANTIQUARK,
    U_QUARK, U_ANTIQUARK, D_QUARK, D_ANTIQUARK,
)
from .schwinger import SchwingerProducer, ProducedPair
from .spin import SpinState, SpinCorrelator


@dataclass
class GeneratedParticle:
    """A hadron produced by string fragmentation."""
    particle_data: ParticleData
    momentum: FourVector
    spin: SpinState
    is_primary: bool  # True if primary, False if from feed-down
    origin_pair: Optional[int] = None  # Index of the Schwinger pair that created this


class StringFragmenter:
    """Lund string fragmentation engine.

    Simplified model that captures the essential physics:
    1. A string is stretched between initial partons
    2. The string breaks via Schwinger pair production
    3. Quark pairs combine into hadrons (mesons or baryons)
    4. Spin correlations are tracked from production through hadronization

    Baryon production: When a diquark-antidiquark pair is produced from
    the string (suppressed by ~0.1 relative to qq-bar), the diquark
    combines with a strange quark to form Lambda/Sigma baryons.
    """

    # Probability of producing a baryon-antibaryon pair at each string break.
    # In PYTHIA this is ~0.09 (diquark suppression), but we boost it here
    # because our simplified string model has fewer breaks per string
    # than the full Lund model. Tuned to match ~0.15 Lambda/event in pp 200 GeV.
    DIQUARK_PROB = 0.25

    # When diquark production fires, probability that it produces a
    # strange baryon (Lambda/Sigma) vs non-strange (proton).
    # In reality ss-bar is suppressed ~0.3 relative to uu-bar, but
    # diquark production preferentially makes strange baryons because
    # the ud diquark is the lightest and couples to s to form Lambda.
    STRANGE_BARYON_PROB = 0.45

    # Fraction of strange baryons that are direct Lambda (vs Sigma0->Lambda)
    # Lambda:Sigma0 ~ 1:3 from spin counting
    LAMBDA_VS_SIGMA0 = 0.25

    def __init__(
        self,
        lund_params: LundParams,
        schwinger_params: SchwingerParams,
        spin_params: SpinParams,
        rng: np.random.Generator,
    ):
        self.lund = lund_params
        self.schwinger_producer = SchwingerProducer(schwinger_params, rng)
        self.spin_correlator = SpinCorrelator(spin_params, rng)
        self.spin_params = spin_params
        self.rng = rng

    def lund_fragmentation_function(self, z: np.ndarray, m_perp: float) -> np.ndarray:
        """Evaluate the symmetric Lund fragmentation function.

        f(z) = N * (1/z) * (1-z)^a * exp(-b * m_perp^2 / z)
        """
        a = self.lund.a
        b = self.lund.b
        with np.errstate(divide='ignore', invalid='ignore'):
            result = (1.0 / z) * (1.0 - z)**a * np.exp(-b * m_perp**2 / z)
            result = np.where((z > 0) & (z < 1), result, 0.0)
        return result

    def sample_z(self, m_perp: float) -> float:
        """Sample z from the Lund fragmentation function using accept-reject."""
        z_test = np.linspace(0.01, 0.99, 200)
        f_test = self.lund_fragmentation_function(z_test, m_perp)
        f_max = f_test.max() * 1.1

        if f_max <= 0:
            return 0.5

        while True:
            z = 0.01 + 0.98 * self.rng.random()
            f_val = self.lund_fragmentation_function(np.array([z]), m_perp)[0]
            if self.rng.random() * f_max < f_val:
                return z

    def fragment_string(
        self,
        string_energy: float,
        initial_quark_pdg: int,
        initial_antiquark_pdg: int,
    ) -> list[GeneratedParticle]:
        """Fragment a string into hadrons.

        The string breaking proceeds iteratively:
        1. Produce qq-bar (or diquark-antidiquark) pairs from the string
        2. When a diquark is produced with a strange quark, form Lambda/Sigma
        3. Meson production from remaining q-qbar combinations
        4. Track spin correlations for ss-bar pairs producing Lambda pairs

        Args:
            string_energy: Total energy of the string (GeV).
            initial_quark_pdg: PDG ID of the quark at one end.
            initial_antiquark_pdg: PDG ID of the antiquark at the other end.

        Returns:
            List of produced hadrons with momenta and spins.
        """
        particles = []
        remaining_energy = string_energy
        pair_index = 0

        # Minimum energy for continued fragmentation
        min_hadron_energy = 2 * PI_ZERO.mass + 0.05

        while remaining_energy > min_hadron_energy:
            # Decide: produce a meson or a baryon pair?
            if (remaining_energy > 2 * LAMBDA.mass + 0.5 and
                    self.rng.random() < self.DIQUARK_PROB):
                # Baryon-antibaryon pair production
                new_particles = self._produce_baryon_pair(
                    remaining_energy, pair_index
                )
                if new_particles:
                    for p in new_particles:
                        particles.append(p)
                        remaining_energy -= p.momentum.e
                    pair_index += 1
                    continue

            # Normal meson production via Schwinger pair
            pair = self.schwinger_producer.produce_pair()
            hadron = self._form_meson_from_pair(pair)
            if hadron is None:
                continue

            m_perp = np.sqrt(hadron.mass**2 + np.sum(pair.pt_quark**2))
            if m_perp >= remaining_energy:
                break

            z = self.sample_z(m_perp)
            hadron_energy = z * remaining_energy
            if hadron_energy < hadron.mass:
                break

            p_long_sq = hadron_energy**2 - m_perp**2
            p_long = np.sqrt(max(p_long_sq, 0))
            if self.rng.random() < 0.5:
                p_long = -p_long

            momentum = FourVector(
                hadron_energy,
                pair.pt_quark[0],
                pair.pt_quark[1],
                p_long,
            )

            particles.append(GeneratedParticle(
                particle_data=hadron,
                momentum=momentum,
                spin=SpinState.unpolarized(),
                is_primary=True,
                origin_pair=pair_index,
            ))

            remaining_energy -= hadron_energy
            pair_index += 1

        return particles

    def _produce_baryon_pair(
        self,
        available_energy: float,
        pair_index: int,
    ) -> Optional[list[GeneratedParticle]]:
        """Produce a baryon-antibaryon pair from the string.

        The Schwinger mechanism produces a strange quark pair (ss-bar)
        and a light diquark pair (ud)-(ud-bar), forming:
          - Lambda(uds) + Lambda-bar(u-bar d-bar s-bar)
          - or Sigma0(uds) + Sigma0-bar(u-bar d-bar s-bar)
          - or non-strange baryons (proton-antiproton)

        The key physics: the ss-bar pair from the vacuum carries
        spin correlations that are transferred to the Lambda hyperons.
        """
        # Flavor selection for the baryon pair
        # Strange baryons (Lambda/Sigma) require ss-bar from the vacuum
        is_strange = self.rng.random() < self.STRANGE_BARYON_PROB
        pair = self.schwinger_producer.produce_pair()

        if is_strange:
            # Produce Lambda-Lambda-bar or Sigma0-Sigma0-bar pair
            return self._produce_lambda_pair(pair, available_energy, pair_index)
        else:
            # Non-strange baryon pair (p p-bar) — less interesting for our analysis
            # but contributes to multiplicity
            return self._produce_proton_pair(available_energy, pair_index)

    def _produce_lambda_pair(
        self,
        ss_pair: ProducedPair,
        available_energy: float,
        pair_index: int,
    ) -> Optional[list[GeneratedParticle]]:
        """Produce a Lambda-Lambda-bar pair (or Sigma0 variants) from ss-bar.

        This is the central physics process for the vacuum probe:
        the ss-bar pair's spin correlation is transferred to the Lambda pair.
        """
        # Need at least enough energy for both baryons
        min_mass = LAMBDA.mass + LAMBDA_BAR.mass
        if available_energy < min_mass + 0.1:
            return None

        # Generate spin states from vacuum ss-bar pair
        s_spin, sbar_spin = self.spin_correlator.generate_vacuum_pair_spins()

        # Decide Lambda vs Sigma0 for each baryon independently
        # (accounts for the ~89% feed-down fraction)
        baryon1_is_primary = self.rng.random() < self.LAMBDA_VS_SIGMA0
        baryon2_is_primary = self.rng.random() < self.LAMBDA_VS_SIGMA0

        m1 = LAMBDA.mass
        m2 = LAMBDA_BAR.mass

        # The Lambda-Lambda-bar pair originates from the same point on the
        # string (the ss-bar vacuum fluctuation). Their kinematics have two
        # components:
        #   1. Relative momentum: from the pair invariant mass above threshold
        #   2. Pair center-of-mass boost: from the string motion at the break point
        #
        # Short-range pairs (small Delta_R) arise when:
        #   - The pair mass is close to threshold (little relative momentum)
        #   - The string break point is nearly at rest (small rapidity boost)
        # Long-range pairs arise when the string is fast at the break point.

        # Relative transverse momentum (from Schwinger tunneling, small)
        pt_rel = self.schwinger_producer.generate_transverse_momentum() * 0.3

        # Pair invariant mass: peaked just above threshold
        # Small excess = close pairs; large excess = separated pairs
        pair_mass = m1 + m2 + self.rng.exponential(0.15)
        pair_mass = min(pair_mass, available_energy * 0.8)

        # Decay the pair system into Lambda + Lambda-bar in pair CM frame
        if pair_mass < m1 + m2:
            return None
        p_star = np.sqrt(
            (pair_mass**2 - (m1 + m2)**2) * (pair_mass**2 - (m1 - m2)**2)
        ) / (2.0 * pair_mass)

        # Isotropic decay direction in pair CM
        cos_th = 2 * self.rng.random() - 1
        sin_th = np.sqrt(1 - cos_th**2)
        phi_decay = 2 * np.pi * self.rng.random()

        px_star = p_star * sin_th * np.cos(phi_decay) + pt_rel[0]
        py_star = p_star * sin_th * np.sin(phi_decay) + pt_rel[1]
        pz_star = p_star * cos_th

        e1_star = np.sqrt(m1**2 + px_star**2 + py_star**2 + pz_star**2)
        e2_star = np.sqrt(m2**2 + px_star**2 + py_star**2 + pz_star**2)

        # Boost the pair system: the string break point has a random
        # longitudinal rapidity (uniform in the string rapidity range)
        # and small transverse momentum
        y_pair = self.rng.normal(0, 0.5)  # Rapidity of the pair system
        pt_pair = self.schwinger_producer.generate_transverse_momentum()
        phi_pair = np.arctan2(pt_pair[1], pt_pair[0])
        pt_pair_mag = np.sqrt(pt_pair[0]**2 + pt_pair[1]**2)

        # Four-vector of the pair system
        mt_pair = np.sqrt(pair_mass**2 + pt_pair_mag**2)
        pair_4vec = FourVector(
            mt_pair * np.cosh(y_pair),
            pt_pair[0],
            pt_pair[1],
            mt_pair * np.sinh(y_pair),
        )

        # Boost daughters from pair CM to lab frame
        beta = pair_4vec.beta_vector()
        mom1_cm = FourVector(e1_star, px_star, py_star, pz_star)
        mom2_cm = FourVector(e2_star, -px_star, -py_star, -pz_star)
        mom1 = mom1_cm.boost(beta)
        mom2 = mom2_cm.boost(beta)

        # Transfer spin to Lambda
        # In SU(6), s-quark carries 100% of Lambda spin
        spin1 = self.spin_correlator.transfer_to_lambda(s_spin)
        spin2 = self.spin_correlator.transfer_to_lambda(sbar_spin)

        # Apply feed-down depolarization for Sigma0 -> Lambda
        if not baryon1_is_primary:
            spin1 = self._apply_sigma0_feeddown(spin1)
        if not baryon2_is_primary:
            spin2 = self._apply_sigma0_feeddown(spin2)

        return [
            GeneratedParticle(
                particle_data=LAMBDA,
                momentum=mom1,
                spin=spin1,
                is_primary=baryon1_is_primary,
                origin_pair=pair_index,
            ),
            GeneratedParticle(
                particle_data=LAMBDA_BAR,
                momentum=mom2,
                spin=spin2,
                is_primary=baryon2_is_primary,
                origin_pair=pair_index,
            ),
        ]

    def _apply_sigma0_feeddown(self, spin: SpinState) -> SpinState:
        """Apply Sigma0 -> Lambda + gamma depolarization.

        The EM decay Sigma0 -> Lambda + gamma reduces the Lambda
        polarization by a factor of -1/3 (the depolarization factor
        from the Sigma0 spin structure).
        """
        depol = self.spin_params.sigma0_depolarization
        return SpinState(
            depol * spin.px,
            depol * spin.py,
            depol * spin.pz,
        )

    def _produce_proton_pair(
        self,
        available_energy: float,
        pair_index: int,
    ) -> Optional[list[GeneratedParticle]]:
        """Produce a proton-antiproton pair (non-strange baryons)."""
        min_mass = PROTON.mass + ANTIPROTON.mass
        if available_energy < min_mass + 0.1:
            return None

        pt = self.schwinger_producer.generate_transverse_momentum() * 0.5
        e_each = available_energy * 0.25  # Take ~half the available energy
        e1 = max(PROTON.mass, e_each)
        e2 = max(ANTIPROTON.mass, e_each)

        p1z_sq = e1**2 - PROTON.mass**2 - pt[0]**2 - pt[1]**2
        p2z_sq = e2**2 - ANTIPROTON.mass**2 - pt[0]**2 - pt[1]**2
        if p1z_sq < 0 or p2z_sq < 0:
            return None

        p1z = np.sqrt(p1z_sq) * (1 if self.rng.random() < 0.5 else -1)
        p2z = -p1z

        return [
            GeneratedParticle(
                particle_data=PROTON,
                momentum=FourVector(e1, pt[0], pt[1], p1z),
                spin=SpinState.unpolarized(),
                is_primary=True,
                origin_pair=pair_index,
            ),
            GeneratedParticle(
                particle_data=ANTIPROTON,
                momentum=FourVector(e2, -pt[0], -pt[1], p2z),
                spin=SpinState.unpolarized(),
                is_primary=True,
                origin_pair=pair_index,
            ),
        ]

    def _form_meson_from_pair(self, pair: ProducedPair) -> Optional[ParticleData]:
        """Form a meson from a Schwinger-produced qq-bar pair."""
        q_pdg = pair.quark.pdg_id
        qbar_pdg = pair.antiquark.pdg_id

        meson_table = {
            (2, -1): PI_PLUS,     # u d-bar
            (1, -2): PI_MINUS,    # d u-bar
            (2, -2): PI_ZERO,     # u u-bar
            (1, -1): PI_ZERO,     # d d-bar
            (2, -3): K_PLUS,      # u s-bar
            (3, -2): K_MINUS,     # s u-bar  (actually s u-bar -> K-)
            (1, -3): K_ZERO_SHORT,  # d s-bar
            (3, -1): K_ZERO_SHORT,  # s d-bar
            (3, -3): K_ZERO_SHORT,  # s s-bar (eta/eta' proxy)
        }

        return meson_table.get((q_pdg, qbar_pdg))


class EventGenerator:
    """Generates complete collision events with multiple strings.

    This is the main interface for producing particles from a collision.
    It handles:
    - Initial parton configuration based on collision type
    - String formation and fragmentation
    - Lambda/Lambda-bar pair production with spin correlations
    """

    def __init__(
        self,
        lund_params: LundParams,
        schwinger_params: SchwingerParams,
        spin_params: SpinParams,
        rng: np.random.Generator,
    ):
        self.fragmenter = StringFragmenter(
            lund_params, schwinger_params, spin_params, rng
        )
        self.rng = rng
        self._next_pair_id = 0

    def _get_unique_pair_id(self) -> int:
        """Get a globally unique pair identifier."""
        pid = self._next_pair_id
        self._next_pair_id += 1
        return pid

    def _reassign_pair_ids(self, particles: list[GeneratedParticle]) -> None:
        """Replace local pair indices with globally unique IDs."""
        local_to_global: dict[int, int] = {}
        for p in particles:
            if p.origin_pair is not None:
                if p.origin_pair not in local_to_global:
                    local_to_global[p.origin_pair] = self._get_unique_pair_id()
                p.origin_pair = local_to_global[p.origin_pair]

    def generate_pp_event(self, sqrt_s: float) -> list[GeneratedParticle]:
        """Generate particles from a proton-proton collision.

        Simplified model:
        - Multiple string systems from the pp interaction
        - Each string fragments independently
        - The number of strings scales with log(sqrt_s)
        """
        particles = []

        # Average number of strings (mini-jets + soft)
        n_strings_mean = 2.0 + 0.5 * np.log(sqrt_s / 10.0)
        n_strings = max(2, self.rng.poisson(n_strings_mean))

        for _ in range(n_strings):
            # String energy fraction
            x = self.rng.exponential(0.3)
            string_energy = max(2.0, min(sqrt_s * x / n_strings, sqrt_s / 2))

            valence_flavors = [U_QUARK.pdg_id, U_QUARK.pdg_id, D_QUARK.pdg_id]
            q_pdg = self.rng.choice(valence_flavors)
            qbar_pdg = -self.rng.choice(valence_flavors)

            string_particles = self.fragmenter.fragment_string(
                string_energy, q_pdg, qbar_pdg
            )
            # Assign globally unique pair IDs
            self._reassign_pair_ids(string_particles)
            particles.extend(string_particles)

        return particles

    def generate_ee_event(self, sqrt_s: float) -> list[GeneratedParticle]:
        """Generate particles from an e+e- collision.

        e+e- -> gamma*/Z -> q q-bar -> hadrons
        Clean environment: single string from initial q-qbar pair.
        """
        flavor_weights = np.array([4, 1, 1])  # u:d:s charge^2 weights
        flavor_weights = flavor_weights / flavor_weights.sum()
        flavor_idx = self.rng.choice(3, p=flavor_weights)

        quarks = [U_QUARK, D_QUARK, S_QUARK]
        antiquarks = [U_ANTIQUARK, D_ANTIQUARK, S_ANTIQUARK]
        q_pdg = quarks[flavor_idx].pdg_id
        qbar_pdg = antiquarks[flavor_idx].pdg_id

        particles = self.fragmenter.fragment_string(sqrt_s, q_pdg, qbar_pdg)
        self._reassign_pair_ids(particles)
        return particles

    def generate_heavy_ion_event(
        self,
        sqrt_s_nn: float,
        n_coll: int,
        global_polarization: float = 0.0,
    ) -> list[GeneratedParticle]:
        """Generate particles from a heavy-ion collision.

        Multiple overlapping strings from nucleon-nucleon collisions,
        plus collective effects (global polarization from vorticity).
        """
        particles = []

        for _ in range(n_coll):
            eff_energy = sqrt_s_nn * self.rng.exponential(0.2)
            eff_energy = max(2.0, min(eff_energy, sqrt_s_nn / 2))

            valence_flavors = [U_QUARK.pdg_id, U_QUARK.pdg_id, D_QUARK.pdg_id]
            q_pdg = self.rng.choice(valence_flavors)
            qbar_pdg = -self.rng.choice(valence_flavors)

            string_particles = self.fragmenter.fragment_string(
                eff_energy, q_pdg, qbar_pdg
            )
            self._reassign_pair_ids(string_particles)

            # Apply global polarization to Lambda/Lambda-bar
            if abs(global_polarization) > 1e-10:
                for p in string_particles:
                    if p.particle_data.pdg_id in (LAMBDA.pdg_id, LAMBDA_BAR.pdg_id):
                        # Global polarization along angular momentum axis (y)
                        p.spin = SpinState(
                            p.spin.px,
                            p.spin.py + global_polarization,
                            p.spin.pz,
                        )

            particles.extend(string_particles)

        return particles
