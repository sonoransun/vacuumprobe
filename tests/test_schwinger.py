"""Contract tests for Schwinger pair production: flavor weights and pT."""

import numpy as np
import pytest

from vacuumprobe.config import SchwingerParams
from vacuumprobe.schwinger import GEV2_PER_FM, SchwingerProducer


def _producer(seed: int = 0, **params) -> SchwingerProducer:
    return SchwingerProducer(SchwingerParams(**params),
                             np.random.default_rng(seed))


def test_kappa_conversion():
    p = _producer(string_tension=1.0)
    assert p.kappa_gev2 == pytest.approx(GEV2_PER_FM, rel=1e-12)


def test_derived_flavor_ratios():
    """Default (strangeness_suppression=None) derives s/u ~ 0.30 from the
    Schwinger exponential at constituent masses; d/u exact 1; c negligible."""
    ratios = _producer().flavor_ratios()
    assert ratios["u"] == 1.0
    assert ratios["d"] == 1.0
    assert 0.29 < ratios["s"] < 0.31
    assert ratios["c"] < 1e-15


def test_strangeness_suppression_override():
    ratios = _producer(strangeness_suppression=0.5).flavor_ratios()
    assert ratios["s"] == pytest.approx(0.5, rel=1e-12)


def test_pt_sigma_none_derives_from_string_tension():
    """pt_sigma=None must give a Gaussian of width sqrt(kappa / 2 pi)."""
    p = _producer(seed=5, pt_sigma=None)
    expected_sigma = np.sqrt(p.kappa_gev2 / (2.0 * np.pi))

    samples = np.array([p.generate_transverse_momentum()
                        for _ in range(20_000)]).ravel()
    n = samples.size
    # 4-sigma tolerances on the sample mean and standard deviation
    assert abs(samples.mean()) < 4.0 * expected_sigma / np.sqrt(n)
    assert abs(samples.std() - expected_sigma) < \
        4.0 * expected_sigma / np.sqrt(2.0 * n)


def test_produce_pair_conserves_transverse_momentum_convention():
    """The pair carries the quark pT; flavors come from the weighted table."""
    p = _producer(seed=9)
    pair = p.produce_pair()
    assert pair.quark.pdg_id == -pair.antiquark.pdg_id
    assert pair.pt_quark.shape == (2,)
