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
from .kinematics import FourVector
from .particles import LAMBDA, LAMBDA_BAR, ParticleData
from .spin import SpinState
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
            config.lund, config.schwinger, config.spin, self.rng
        )

    def generate_event(self, event_id: int) -> CollisionEvent:
        """Generate a single collision event based on configuration."""
        ctype = self.config.collision_type

        if ctype == CollisionType.PP:
            particles = self.event_gen.generate_pp_event(self.config.sqrt_s)
        elif ctype == CollisionType.EE:
            particles = self.event_gen.generate_ee_event(self.config.sqrt_s)
        elif ctype == CollisionType.HEAVY_ION:
            # Sample number of collisions (centrality)
            n_coll = max(1, self.rng.poisson(
                self.config.heavy_ion.n_coll_central // 10  # Use ~10% for tractability
            ))
            particles = self.event_gen.generate_heavy_ion_event(
                self.config.sqrt_s,
                n_coll,
                self.config.heavy_ion.global_polarization,
            )
        else:
            raise ValueError(f"Unknown collision type: {ctype}")

        return CollisionEvent(
            event_id=event_id,
            collision_type=ctype,
            sqrt_s=self.config.sqrt_s,
            particles=particles,
        )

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
