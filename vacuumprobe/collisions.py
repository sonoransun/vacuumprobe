"""
Collision event generation for multiple collision systems.

Wraps the string fragmentation engine to produce complete events
for proton-proton, heavy-ion, and e+e- collisions, with proper
kinematic distributions.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field

from .config import SimulationConfig, CollisionType
from .kinematics import two_body_decay_polarized
from .particles import (
    ALPHA_LAMBDA, ALPHA_LAMBDA_BAR, LAMBDA, LAMBDA_BAR,
    PI_MINUS, PROTON,
)
from .string_fragmentation import EventGenerator, GeneratedParticle


@dataclass
class CollisionEvent:
    """A single collision event with all produced particles."""
    event_id: int
    collision_type: CollisionType
    sqrt_s: float
    particles: list[GeneratedParticle] = field(default_factory=list)

    @property
    def multiplicity(self) -> int:
        return len(self.particles)

    @property
    def lambdas(self) -> list[GeneratedParticle]:
        return [p for p in self.particles if p.particle_data.pdg_id == LAMBDA.pdg_id]

    @property
    def lambda_bars(self) -> list[GeneratedParticle]:
        return [p for p in self.particles if p.particle_data.pdg_id == LAMBDA_BAR.pdg_id]

    @property
    def lambda_lambda_bar_pairs(self) -> list[tuple[GeneratedParticle, GeneratedParticle]]:
        """All Lambda-Lambda-bar pairs in this event."""
        pairs = []
        for lam in self.lambdas:
            for lbar in self.lambda_bars:
                pairs.append((lam, lbar))
        return pairs

    @property
    def lambda_lambda_pairs(self) -> list[tuple[GeneratedParticle, GeneratedParticle]]:
        """All Lambda-Lambda (same-sign) pairs."""
        lams = self.lambdas
        pairs = []
        for i in range(len(lams)):
            for j in range(i + 1, len(lams)):
                pairs.append((lams[i], lams[j]))
        return pairs

    @property
    def lambda_bar_lambda_bar_pairs(self) -> list[tuple[GeneratedParticle, GeneratedParticle]]:
        """All Lambda-bar-Lambda-bar (same-sign) pairs."""
        lbars = self.lambda_bars
        pairs = []
        for i in range(len(lbars)):
            for j in range(i + 1, len(lbars)):
                pairs.append((lbars[i], lbars[j]))
        return pairs


class CollisionSimulator:
    """Main simulator that generates collision events for any system."""

    def __init__(self, config: SimulationConfig):
        self.config = config
        self.rng = np.random.default_rng(config.random_seed)
        self.event_gen = EventGenerator(
            config.lund, config.schwinger, config.fragmentation,
            config.spin, self.rng,
        )

    def generate_event(self, event_id: int) -> CollisionEvent:
        """Generate a single collision event based on configuration."""
        ctype = self.config.collision_type

        if ctype == CollisionType.PP:
            particles = self.event_gen.generate_pp_event(self.config.sqrt_s)
        elif ctype == CollisionType.EE:
            particles = self.event_gen.generate_ee_event(self.config.sqrt_s)
        elif ctype == CollisionType.HEAVY_ION:
            hi = self.config.heavy_ion
            # Minimum-bias impact parameter: dP(b) ~ b up to b_max
            b_frac = np.sqrt(self.rng.random())
            # Glauber-shaped centrality dependence of binary collisions
            n_coll_mean = hi.n_coll_central * (1.0 - b_frac**2) ** 2
            # Only ~10% of the binary collisions are simulated for tractability
            n_coll = max(1, self.rng.poisson(max(n_coll_mean, 1.0) / 10.0))

            # Vorticity-driven global polarization: grows toward peripheral
            # collisions (larger angular momentum), directed along the
            # event angular momentum (perpendicular to the reaction plane,
            # which has a random azimuth psi). Normalization: the measured
            # global polarization is the LAMBDA-YIELD-weighted average, and
            # the yield ~ n_coll ~ (1-b_frac^2)^2 anti-correlates with
            # b_frac. With b_frac = sqrt(u), u ~ U(0,1):
            #   E[(1-u)^2 sqrt(u)] = 16/105,  E[(1-u)^2] = 1/3,
            # so the factor (1/3)/(16/105) = 35/16 makes the yield-weighted
            # mean polarization equal the configured value.
            psi = 2.0 * np.pi * self.rng.random()
            p_mag = (35.0 / 16.0) * hi.global_polarization * b_frac
            pol_vec = p_mag * np.array([-np.sin(psi), np.cos(psi), 0.0])

            particles = self.event_gen.generate_heavy_ion_event(
                self.config.sqrt_s,
                n_coll,
                pol_vec,
            )
        else:
            raise ValueError(f"Unknown collision type: {ctype}")

        if self.config.spin.decay_mode == "physical":
            for p in particles:
                if p.particle_data.pdg_id in (LAMBDA.pdg_id, LAMBDA_BAR.pdg_id):
                    self._decay_lambda(p)

        return CollisionEvent(
            event_id=event_id,
            collision_type=ctype,
            sqrt_s=self.config.sqrt_s,
            particles=particles,
        )

    def _decay_lambda(self, particle: GeneratedParticle) -> None:
        """Decay a Lambda (Lambda-bar) into the charged reconstruction
        channel p pi- (p-bar pi+), with the parity-violating angular
        distribution 1 + alpha * P * cos(theta) about the particle's
        polarization axis. Daughters are stored boosted to the lab frame,
        baryon first.
        """
        is_lambda = particle.particle_data.pdg_id == LAMBDA.pdg_id
        alpha = ALPHA_LAMBDA if is_lambda else ALPHA_LAMBDA_BAR

        pvec = particle.spin.polarization_vector
        pol = float(np.linalg.norm(pvec))
        if pol > 1e-12:
            axis = pvec / pol
        else:
            # Unpolarized: the distribution is isotropic; any axis works.
            axis = np.array([0.0, 0.0, 1.0])
        # Guard against |P| slightly above 1 (e.g. heavy-ion global-
        # polarization offset added to an already unit-length spin vector).
        pol = min(pol, 1.0)

        baryon, pion = two_body_decay_polarized(
            particle.particle_data.mass, PROTON.mass, PI_MINUS.mass,
            pol, alpha, axis, self.rng,
        )
        beta = particle.momentum.beta_vector()
        particle.daughters = (baryon.boost(beta), pion.boost(beta))

    def generate_events(self, n_events: int | None = None,
                        progress_callback=None) -> list[CollisionEvent]:
        """Generate multiple collision events.

        Args:
            n_events: Number of events (defaults to config.n_events).
            progress_callback: Optional callable(current, total) for progress.

        Returns:
            List of CollisionEvent objects.
        """
        n = n_events or self.config.n_events
        events = []

        for i in range(n):
            event = self.generate_event(i)
            events.append(event)
            if progress_callback and (i + 1) % max(1, n // 20) == 0:
                progress_callback(i + 1, n)

        return events
