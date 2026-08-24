"""
Collision event generation for multiple collision systems.

Wraps the string fragmentation engine to produce complete events
for proton-proton, heavy-ion, and e+e- collisions, with proper
kinematic distributions.
"""

from __future__ import annotations

import multiprocessing
from dataclasses import dataclass, field, replace

import numpy as np

from .config import SimulationConfig, CollisionType
from .junction import BaryonTransport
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
    # Event metadata, set for HEAVY_ION events only (None otherwise):
    # sampled impact-parameter fraction b/b_max in [0, 1], number of
    # simulated binary collisions, and reaction-plane azimuth (radians).
    impact_parameter_frac: float | None = None
    n_coll: int | None = None
    reaction_plane_psi: float | None = None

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
        # Constructed unconditionally (no RNG consumed at build time);
        # draws happen only when config.junction.mode != "off".
        # Beam Z/A feeds the quark-mode isobar discriminator (stopped
        # B/Q = A/Z); pp beams are pure protons, z_over_a = 1.0.
        if config.collision_type == CollisionType.HEAVY_ION:
            z_over_a = (config.heavy_ion.charge_number_Z
                        / config.heavy_ion.nucleon_number_A)
        else:
            z_over_a = 1.0
        self.baryon_transport = BaryonTransport(
            config.junction, config.schwinger, self.rng, z_over_a=z_over_a)

    def generate_event(self, event_id: int) -> CollisionEvent:
        """Generate a single collision event based on configuration."""
        ctype = self.config.collision_type
        b_frac = n_coll = psi = None

        if ctype == CollisionType.PP:
            particles = self.event_gen.generate_pp_event(self.config.sqrt_s)
        elif ctype == CollisionType.EE:
            particles = self.event_gen.generate_ee_event(self.config.sqrt_s)
        elif ctype == CollisionType.HEAVY_ION:
            hi = self.config.heavy_ion
            # Minimum-bias impact parameter: dP(b) ~ b up to b_max
            b_frac = float(np.sqrt(self.rng.random()))
            # Glauber-shaped centrality dependence of binary collisions
            n_coll_mean = hi.n_coll_central * (1.0 - b_frac**2) ** 2
            # Only ~10% of the binary collisions are simulated for tractability
            n_coll = int(max(1, self.rng.poisson(max(n_coll_mean, 1.0) / 10.0)))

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

        # Baryon-number transport (gluon junction / quark stopping). Off by
        # default: consumes no RNG and leaves every seeded result untouched.
        # e+e- has no incoming baryon number. Runs BEFORE the decay pass so
        # a junction-stopped Lambda decays like any other.
        if (self.config.junction.mode != "off" and
                ctype != CollisionType.EE):
            n_pairs = n_coll if ctype == CollisionType.HEAVY_ION else 1
            particles.extend(self.baryon_transport.stopped_baryons(
                self.config.sqrt_s, max(1, n_pairs or 1)))

        if self.config.spin.decay_mode == "physical":
            for p in particles:
                if p.particle_data.pdg_id in (LAMBDA.pdg_id, LAMBDA_BAR.pdg_id):
                    self._decay_lambda(p)

        return CollisionEvent(
            event_id=event_id,
            collision_type=ctype,
            sqrt_s=self.config.sqrt_s,
            particles=particles,
            impact_parameter_frac=b_frac,
            n_coll=n_coll,
            reaction_plane_psi=psi,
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
                        progress_callback=None,
                        workers: int | None = None) -> list[CollisionEvent]:
        """Generate multiple collision events.

        Args:
            n_events: Number of events (defaults to config.n_events).
            progress_callback: Optional callable(current, total) for progress.
                In parallel mode it fires once per completed chunk.
            workers: None (default) generates serially from this simulator's
                single RNG stream. N > 1 splits the events into N contiguous
                chunks generated in parallel processes, each from its own
                RNG seeded via SeedSequence(config.random_seed).spawn(N).
                Parallel results are deterministic given (seed, workers) but
                differ from serial single-stream results (and from other
                worker counts) because the RNG streams differ.

        Returns:
            List of CollisionEvent objects (event_id 0..n-1 in order).
        """
        n = n_events if n_events is not None else self.config.n_events

        if workers is not None and workers > 1:
            return self._generate_events_parallel(n, workers, progress_callback)

        events = []
        for i in range(n):
            event = self.generate_event(i)
            events.append(event)
            if progress_callback and (i + 1) % max(1, n // 20) == 0:
                progress_callback(i + 1, n)

        return events

    def _generate_events_parallel(self, n: int, workers: int,
                                  progress_callback=None) -> list[CollisionEvent]:
        """Generate n events across `workers` spawned processes."""
        children = np.random.SeedSequence(self.config.random_seed).spawn(workers)
        base, extra = divmod(n, workers)
        chunks = []
        offset = 0
        for w in range(workers):
            size = base + (1 if w < extra else 0)
            if size == 0:
                continue
            # Draw the child seed as an integer so the worker's config
            # stays a plain SimulationConfig.
            child_seed = int(children[w].generate_state(1, np.uint64)[0])
            chunks.append((replace(self.config, random_seed=child_seed),
                           offset, size))
            offset += size

        ctx = multiprocessing.get_context("spawn")
        events = []
        with ctx.Pool(processes=len(chunks)) as pool:
            for chunk_events in pool.imap(_generate_event_chunk, chunks):
                events.extend(chunk_events)
                if progress_callback:
                    progress_callback(len(events), n)
        return events


def _generate_event_chunk(
    chunk: tuple[SimulationConfig, int, int],
) -> list[CollisionEvent]:
    """Worker for parallel generation: one contiguous block of event ids.

    Top-level so it is picklable under the spawn start method.
    """
    config, offset, size = chunk
    simulator = CollisionSimulator(config)
    return [simulator.generate_event(offset + i) for i in range(size)]
