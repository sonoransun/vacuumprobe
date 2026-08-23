"""Contract tests for spin correlation physics."""

import numpy as np
import pytest

from vacuumprobe.config import PairSpinHypothesis, SpinParams
from vacuumprobe.spin import (
    SpinCorrelator,
    SpinState,
    expected_correlation_su6,
)


def _correlator(seed: int = 0, **params) -> SpinCorrelator:
    return SpinCorrelator(SpinParams(**params), np.random.default_rng(seed))


def test_expected_correlation_su6_default_feeddown():
    # ((1 - 0.25) + 0.25/9)^2 / 3 = 0.2016
    assert expected_correlation_su6(0.25, 1.0 / 9.0) == \
        pytest.approx(0.20165, rel=1e-3)


def test_expected_correlation_su6_limits():
    assert expected_correlation_su6(0.0) == pytest.approx(1.0 / 3.0, rel=1e-12)
    # Full feed-down: only the 1/9 chain factor survives, squared
    assert expected_correlation_su6(1.0) == \
        pytest.approx((1.0 / 9.0) ** 2 / 3.0, rel=1e-12)


def test_pair_decoherence_scales_pair_product_by_D():
    """Each spin is scaled by sqrt(D) so the PAIR product carries exactly D."""
    corr = _correlator(decoherence_scale=0.8)
    s1 = SpinState(0.0, 0.0, 1.0)
    s2 = SpinState(0.6, 0.0, 0.8)
    dr = 1.1
    D = np.exp(-dr**2 / (2.0 * 0.8**2))

    d1, d2 = corr.apply_pair_decoherence(s1, s2, dr)
    dot_before = np.dot(s1.polarization_vector, s2.polarization_vector)
    dot_after = np.dot(d1.polarization_vector, d2.polarization_vector)

    assert dot_after == pytest.approx(D * dot_before, rel=1e-12)
    assert d1.polarization_magnitude == pytest.approx(np.sqrt(D), rel=1e-12)
    assert d2.polarization_magnitude == pytest.approx(np.sqrt(D), rel=1e-12)


def test_pair_decoherence_no_op_at_zero_separation():
    corr = _correlator(decoherence_scale=0.8)
    s1, s2 = SpinState(0.0, 0.0, 1.0), SpinState(0.0, 0.0, -1.0)
    d1, d2 = corr.apply_pair_decoherence(s1, s2, 0.0)
    np.testing.assert_allclose(d1.polarization_vector, s1.polarization_vector)
    np.testing.assert_allclose(d2.polarization_vector, s2.polarization_vector)


def test_aligned_pairs_are_parallel_unit_vectors():
    corr = _correlator(pair_spin_hypothesis=PairSpinHypothesis.ALIGNED,
                       vacuum_spin_correlation=1.0)
    for _ in range(20):
        s1, s2 = corr.generate_vacuum_pair_spins()
        assert s1.polarization_magnitude == pytest.approx(1.0, rel=1e-12)
        np.testing.assert_allclose(
            s1.polarization_vector, s2.polarization_vector, atol=1e-12)


def test_singlet_pairs_are_antiparallel_unit_vectors():
    corr = _correlator(pair_spin_hypothesis=PairSpinHypothesis.SINGLET,
                       vacuum_spin_correlation=1.0)
    for _ in range(20):
        s1, s2 = corr.generate_vacuum_pair_spins()
        assert s1.polarization_magnitude == pytest.approx(1.0, rel=1e-12)
        np.testing.assert_allclose(
            s1.polarization_vector, -s2.polarization_vector, atol=1e-12)


def test_uncorrelated_pairs_are_unpolarized():
    corr = _correlator(pair_spin_hypothesis=PairSpinHypothesis.UNCORRELATED)
    for _ in range(20):
        s1, s2 = corr.generate_vacuum_pair_spins()
        assert s1.polarization_magnitude == 0.0
        assert s2.polarization_magnitude == 0.0


def test_zero_vacuum_correlation_gives_unpolarized():
    corr = _correlator(pair_spin_hypothesis=PairSpinHypothesis.ALIGNED,
                       vacuum_spin_correlation=0.0)
    for _ in range(20):
        s1, s2 = corr.generate_vacuum_pair_spins()
        assert s1.polarization_magnitude == 0.0
        assert s2.polarization_magnitude == 0.0
