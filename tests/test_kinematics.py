"""Contract tests for kinematics: Lorentz boosts and two-body decays."""

import numpy as np
import pytest

from vacuumprobe.kinematics import (
    FourVector,
    two_body_decay,
    two_body_decay_polarized,
)
from vacuumprobe.particles import LAMBDA, PI_MINUS, PROTON


def _random_boost(rng: np.random.Generator) -> np.ndarray:
    """Random beta vector with |beta| < 1."""
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    return rng.uniform(0.1, 0.9) * direction


def _components(fv: FourVector) -> np.ndarray:
    return np.array([fv.e, fv.px, fv.py, fv.pz])


def test_boost_round_trip_returns_original():
    rng = np.random.default_rng(7)
    for _ in range(50):
        fv = FourVector.from_mass_and_momentum(
            LAMBDA.mass, *rng.normal(0.0, 2.0, size=3))
        beta = _random_boost(rng)
        back = fv.boost(beta).boost(-beta)
        np.testing.assert_allclose(
            _components(back), _components(fv), rtol=1e-10, atol=1e-12)


def test_boost_to_own_rest_frame_gives_zero_momentum():
    fv = FourVector.from_mass_and_momentum(LAMBDA.mass, 0.7, -0.4, 1.9)
    rest = fv.boost_to_rest_frame_of(fv)
    np.testing.assert_allclose(rest.p3, 0.0, atol=1e-12)
    assert rest.e == pytest.approx(LAMBDA.mass, rel=1e-10)


def test_invariant_mass_preserved_under_boost():
    rng = np.random.default_rng(13)
    for _ in range(50):
        fv = FourVector.from_mass_and_momentum(
            rng.uniform(0.1, 2.0), *rng.normal(0.0, 3.0, size=3))
        boosted = fv.boost(_random_boost(rng))
        assert boosted.mass == pytest.approx(fv.mass, rel=1e-10)


def test_two_body_decay_momentum_balance_and_energy_sum():
    rng = np.random.default_rng(21)
    for _ in range(50):
        d1, d2 = two_body_decay(LAMBDA.mass, PROTON.mass, PI_MINUS.mass, rng)
        np.testing.assert_allclose(d1.p3 + d2.p3, 0.0, atol=1e-12)
        assert d1.e + d2.e == pytest.approx(LAMBDA.mass, rel=1e-12)
        assert d1.mass == pytest.approx(PROTON.mass, rel=1e-10)
        assert d2.mass == pytest.approx(PI_MINUS.mass, rel=1e-10)


def test_two_body_decay_below_threshold_raises():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        two_body_decay(1.0, PROTON.mass, PI_MINUS.mass, rng)


def test_polarized_decay_daughters_back_to_back():
    rng = np.random.default_rng(3)
    axis = np.array([0.0, 0.0, 1.0])
    for _ in range(50):
        d1, d2 = two_body_decay_polarized(
            LAMBDA.mass, PROTON.mass, PI_MINUS.mass,
            polarization=0.5, alpha=0.747, spin_axis=axis, rng=rng)
        np.testing.assert_allclose(d1.p3 + d2.p3, 0.0, atol=1e-12)
        assert d1.e + d2.e == pytest.approx(LAMBDA.mass, rel=1e-12)


def test_polarized_decay_mean_cos_theta():
    """dN/dcos(theta) ~ 1 + alpha*P*cos(theta) gives <cos theta> = alpha*P/3."""
    rng = np.random.default_rng(42)
    n = 40_000
    alpha, P = 0.747, 1.0
    axis = np.array([1.0, 2.0, 2.0]) / 3.0  # non-trivial unit axis
    cos_thetas = np.empty(n)
    for i in range(n):
        d1, _ = two_body_decay_polarized(
            LAMBDA.mass, PROTON.mass, PI_MINUS.mass,
            polarization=P, alpha=alpha, spin_axis=axis, rng=rng)
        cos_thetas[i] = np.dot(d1.p3, axis) / np.linalg.norm(d1.p3)

    expected = alpha * P / 3.0
    sem = cos_thetas.std() / np.sqrt(n)
    assert abs(cos_thetas.mean() - expected) < 4.0 * sem
