"""Baryon-number transport (gluon junction, junction.py) contracts."""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vacuumprobe.collisions import CollisionSimulator
from vacuumprobe.config import (CollisionType, HeavyIonParams, JunctionParams,
                                SimulationConfig)
from vacuumprobe.junction import BaryonTransport, net_quantum_numbers
from vacuumprobe.particles import PROTON


def _transport(mode, z_over_a=1.0, seed=7, **kw):
    return BaryonTransport(JunctionParams(mode=mode, **kw),
                           SimulationConfig().schwinger,
                           np.random.default_rng(seed), z_over_a=z_over_a)


def test_mode_validation():
    with pytest.raises(ValueError):
        JunctionParams(mode="bogus")


def test_off_is_inert():
    """Default mode produces no remnants and consumes no randomness."""
    cfg = SimulationConfig(n_events=150, random_seed=11)
    events = CollisionSimulator(cfg).generate_events()
    assert all(not p.is_beam_remnant for e in events for p in e.particles)
    assert _transport("off").stopped_baryons(200.0) == []


def test_beam_rapidity():
    y = BaryonTransport.beam_rapidity(200.0)
    assert math.isclose(math.cosh(y), 200.0 / (2 * PROTON.mass), rel_tol=1e-12)


def test_baryon_number_conservation_and_kinematics():
    tr = _transport("junction")
    rem = tr.stopped_baryons(200.0, n_pairs=1)
    assert len(rem) == 2  # one per incoming beam proton
    y_beam = tr.beam_rapidity(200.0)
    for p in rem:
        assert p.is_beam_remnant and p.particle_data.baryon_number == 1
        assert abs(p.momentum.rapidity) <= y_beam + 1e-9
        m = p.momentum
        assert abs(m.e**2 - m.px**2 - m.py**2 - m.pz**2
                   - p.particle_data.mass**2) < 1e-9


def test_slope_recovery():
    """Mean rapidity loss matches 1/slope for both mechanisms (4 sigma)."""
    for mode, slope in (("junction", 0.64), ("quark", 1.4)):
        tr = _transport(mode)
        y_beam = tr.beam_rapidity(200.0)
        # signed per-beam dy: remnants alternate beam sign (+, -)
        dys = []
        for _ in range(4000):
            a, b = tr.stopped_baryons(200.0)
            dys.append(y_beam - a.momentum.rapidity)
            dys.append(y_beam + b.momentum.rapidity)
        dys = np.array(dys)
        mean, sem = dys.mean(), dys.std() / np.sqrt(len(dys))
        assert abs(mean - 1.0 / slope) < 4 * sem + 0.02  # small truncation bias


def test_junction_charge_democracy():
    """Junction-stopped baryons: ~half a unit of charge, derived Lambda share."""
    tr = _transport("junction")
    rem = [p for _ in range(6000) for p in tr.stopped_baryons(200.0)]
    charges = np.array([p.particle_data.charge for p in rem])
    f_lam = np.mean([p.particle_data.name == "Lambda" for p in rem])
    assert 0.08 < tr.strange_fraction < 0.18  # derived from Schwinger weights
    assert abs(f_lam - tr.strange_fraction) < 0.02
    expected_q = (1.0 - tr.strange_fraction) / 2.0
    assert abs(charges.mean() - expected_q) < 0.02


def test_quark_mode_charge_tracks_baryon_number():
    tr = _transport("quark")
    rem = [p for _ in range(500) for p in tr.stopped_baryons(200.0)]
    assert all(p.particle_data.name == "p" for p in rem)


def test_net_quantum_numbers_baryon_sector():
    """End to end: baryon-sector B/Q is ~2 (junction) and exactly 1 (quark)."""
    ratios = {}
    for mode in ("junction", "quark"):
        cfg = SimulationConfig(n_events=800, random_seed=5,
                               junction=JunctionParams(mode=mode))
        events = CollisionSimulator(cfg).generate_events()
        net_b = net_q = 0.0
        for e in events:
            b, q = net_quantum_numbers(e.particles, baryons_only=True)
            net_b += b
            net_q += q
        assert net_b == 2 * len(events)  # transport conserves baryon number
        ratios[mode] = net_b / net_q
    assert ratios["quark"] == pytest.approx(1.0)
    assert 1.8 < ratios["junction"] < 2.9  # ~2x: the Science 393, 727 signal


def test_quark_mode_isobar_composition():
    """Quark transport mirrors the beam: p fraction = Z/A (B/Q = A/Z).

    The isobar discriminator (STAR Ru-96/Zr-96): in valence-quark
    transport the charge rides with the baryon number, so a Z/A beam
    stops protons with probability Z/A. Gold: Z/A = 79/197 = 0.401.
    """
    z_over_a = 79.0 / 197.0
    tr = _transport("quark", z_over_a=z_over_a)
    rem = [p for _ in range(3000) for p in tr.stopped_baryons(200.0)]
    assert len(rem) >= 5000
    assert all(p.particle_data.baryon_number == 1 for p in rem)
    assert {p.particle_data.name for p in rem} == {"p", "n"}
    f_p = np.mean([p.particle_data.name == "p" for p in rem])
    sigma = math.sqrt(z_over_a * (1.0 - z_over_a) / len(rem))
    assert abs(f_p - z_over_a) < 4 * sigma
    # Pure-proton beams (pp): valence identity survives, exclusively protons
    tr_pp = _transport("quark", z_over_a=1.0)
    rem_pp = [p for _ in range(300) for p in tr_pp.stopped_baryons(200.0)]
    assert all(p.particle_data.name == "p" for p in rem_pp)


def test_junction_mode_ignores_z_over_a():
    """Junction transport is Z/A-independent (isospin-symmetric sea).

    The implementation never reads z_over_a in junction mode, so the
    contract is pinned at its strongest: same seed -> bit-identical
    remnants (species AND kinematics), whatever the beam's Z/A.
    """
    tr_a = _transport("junction", z_over_a=1.0)
    tr_b = _transport("junction", z_over_a=0.4)
    rem_a = [p for _ in range(500) for p in tr_a.stopped_baryons(200.0)]
    rem_b = [p for _ in range(500) for p in tr_b.stopped_baryons(200.0)]
    assert len(rem_a) == len(rem_b) == 1000
    for a, b in zip(rem_a, rem_b):
        assert a.particle_data.name == b.particle_data.name
        assert (a.momentum.e, a.momentum.px, a.momentum.py, a.momentum.pz) \
            == (b.momentum.e, b.momentum.px, b.momentum.py, b.momentum.pz)


def test_junction_energy_scaling_midrapidity_fraction():
    """|y| < 1 landing fraction follows the analytic truncated-exponential F.

    dy ~ Exp(alpha) truncated to [0, 2 y_beam], remnant at y_beam - dy, so
      F(y_beam) = [e^{-a(yb-1)} - e^{-a(yb+1)}] / [1 - e^{-2 a yb}]
    and across beam energies F scales as exp(-alpha (yb1 - yb2)).
    """
    alpha = JunctionParams().junction_slope
    n_pairs = 10_000
    fracs, sigmas, y_beams = {}, {}, {}
    for energy, seed in ((62.4, 17), (900.0, 18)):
        tr = _transport("junction", seed=seed)
        yb = tr.beam_rapidity(energy)
        rem = tr.stopped_baryons(energy, n_pairs=n_pairs)
        n = len(rem)
        assert n == 2 * n_pairs
        frac = np.mean([abs(p.momentum.rapidity) < 1.0 for p in rem])
        f_analytic = ((math.exp(-alpha * (yb - 1.0))
                       - math.exp(-alpha * (yb + 1.0)))
                      / (1.0 - math.exp(-2.0 * alpha * yb)))
        sigma = math.sqrt(f_analytic * (1.0 - f_analytic) / n)
        assert abs(frac - f_analytic) < 4 * sigma, (energy, frac, f_analytic)
        fracs[energy], sigmas[energy], y_beams[energy] = frac, sigma, yb
    # Cross-energy scaling of F: exp(-alpha * (yb1 - yb2))
    r_sim = fracs[62.4] / fracs[900.0]
    r_pred = math.exp(-alpha * (y_beams[62.4] - y_beams[900.0]))
    r_err = r_sim * math.sqrt((sigmas[62.4] / fracs[62.4]) ** 2
                              + (sigmas[900.0] / fracs[900.0]) ** 2)
    assert abs(r_sim - r_pred) < 4 * r_err, (r_sim, r_pred)


def test_heavy_ion_junction_end_to_end():
    """Au-like beam, junction mode: remnants land flagged, p and n both."""
    cfg = SimulationConfig(
        collision_type=CollisionType.HEAVY_ION,
        n_events=30, random_seed=9,
        junction=JunctionParams(mode="junction"),
        heavy_ion=HeavyIonParams(n_coll_central=20, charge_number_Z=79),
    )
    events = CollisionSimulator(cfg).generate_events()
    rem = [p for e in events for p in e.particles if p.is_beam_remnant]
    assert len(rem) == 2 * sum(e.n_coll for e in events)  # 2 per NN pair
    assert all(p.particle_data.baryon_number == 1 for p in rem)
    names = {p.particle_data.name for p in rem}
    assert "p" in names and "n" in names  # sea-democratic hadronization


def test_cli_junction_flag():
    """simulate --junction quark runs end to end from the command line."""
    root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "-m", "vacuumprobe", "simulate",
         "--events", "120", "--seed", "3", "--junction", "quark",
         "--no-plots"],
        cwd=root, capture_output=True, text=True, timeout=180,
    )
    assert res.returncode == 0, res.stderr[-2000:]
