"""Contract tests for the studies replay engine (closed-form recomputation)."""

import numpy as np
import pytest

from vacuumprobe.config import PairSpinHypothesis
from vacuumprobe.studies.runner import (
    ALPHA_PROD,
    PairArrays,
    hypothesis_factor,
    replay_correlations,
    sample_costheta_from_P,
)


def _pair_arrays(i1, i2, dot12, same_origin, delta_r,
                 n_particles) -> PairArrays:
    n = len(i1)
    return PairArrays(
        i1=np.asarray(i1, dtype=np.int64),
        i2=np.asarray(i2, dtype=np.int64),
        dot12=np.asarray(dot12, dtype=float),
        same_origin=np.asarray(same_origin, dtype=bool),
        delta_r=np.asarray(delta_r, dtype=float),
        is_short=np.ones(n, dtype=bool),
        n_particles=n_particles,
        n_events=1,
        seed=0,
    )


def test_sample_costheta_moments():
    """For constant P the sample mean of cos(theta*) is ALPHA_PROD*P/3."""
    n = 200_000
    P_val = 0.2
    rng = np.random.default_rng(31)
    cts = sample_costheta_from_P(np.full(n, P_val), rng)
    assert cts.min() >= -1.0 and cts.max() <= 1.0
    expected = ALPHA_PROD * P_val / 3.0
    sem = cts.std() / np.sqrt(n)
    assert abs(cts.mean() - expected) < 4.0 * sem


def test_hypothesis_factor_values():
    assert hypothesis_factor(PairSpinHypothesis.ALIGNED) == \
        pytest.approx(1.0 / 3.0, rel=1e-12)
    assert hypothesis_factor(PairSpinHypothesis.SINGLET) == -1.0
    assert hypothesis_factor(PairSpinHypothesis.SINGLET, quantum=False) == \
        pytest.approx(-1.0 / 3.0, rel=1e-12)
    assert hypothesis_factor(PairSpinHypothesis.UNCORRELATED) == 0.0


def test_replay_same_origin_gets_h_f1_f2_D():
    """Same-origin pairs: P = h * f1 * f2 * D(Delta_R).

    feeddown_fraction=1.0 makes every per-particle draw deterministic
    (f = sigma0_depolarization for all), so the expectation is exact.
    """
    dr = np.array([0.0, 0.5, 1.2])
    pa = _pair_arrays(i1=[0, 1, 2], i2=[3, 4, 5], dot12=[1.0, 1.0, 1.0],
                      same_origin=[True, True, True], delta_r=dr,
                      n_particles=6)
    depol = 1.0 / 9.0
    scale = 0.8
    P = replay_correlations(
        pa, np.random.default_rng(0),
        hypothesis=PairSpinHypothesis.ALIGNED,
        feeddown_fraction=1.0, sigma0_depolarization=depol,
        vacuum_spin_correlation=1.0, decoherence_scale=scale,
    )
    expected = (1.0 / 3.0) * depol**2 * np.exp(-dr**2 / (2.0 * scale**2))
    np.testing.assert_allclose(P, expected, rtol=1e-12)

    # No feed-down: pure h * D
    P = replay_correlations(
        pa, np.random.default_rng(0),
        feeddown_fraction=0.0, decoherence_scale=scale,
    )
    np.testing.assert_allclose(
        P, (1.0 / 3.0) * np.exp(-dr**2 / (2.0 * scale**2)), rtol=1e-12)


def test_replay_cross_origin_keeps_scaled_dot():
    """Cross-origin pairs carry dot12/3 (times feed-down), no decoherence."""
    pa = _pair_arrays(i1=[0], i2=[1], dot12=[0.6], same_origin=[False],
                      delta_r=[2.5], n_particles=2)
    P = replay_correlations(pa, np.random.default_rng(0),
                            feeddown_fraction=0.0)
    assert P[0] == pytest.approx(0.6 / 3.0, rel=1e-12)


def test_replay_cross_origin_mean_zero():
    """Combinatorial background: random relative axes average to zero."""
    n = 20_000
    rng = np.random.default_rng(47)
    # dot of two isotropic unit vectors is uniform on [-1, 1]
    pa = _pair_arrays(
        i1=np.arange(n), i2=n + np.arange(n),
        dot12=rng.uniform(-1.0, 1.0, size=n),
        same_origin=np.zeros(n, dtype=bool),
        delta_r=rng.uniform(0.0, 3.0, size=n),
        n_particles=2 * n,
    )
    P = replay_correlations(pa, np.random.default_rng(0))
    sem = P.std() / np.sqrt(n)
    assert abs(P.mean()) < 4.0 * sem


def test_replay_uncorrelated_is_all_zero():
    pa = _pair_arrays(i1=[0, 1], i2=[2, 3], dot12=[1.0, 0.4],
                      same_origin=[True, False], delta_r=[0.1, 1.0],
                      n_particles=4)
    P = replay_correlations(pa, np.random.default_rng(0),
                            hypothesis=PairSpinHypothesis.UNCORRELATED)
    np.testing.assert_array_equal(P, 0.0)
