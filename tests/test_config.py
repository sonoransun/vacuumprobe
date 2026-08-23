"""Contract tests for configuration defaults and presets."""

import pytest

from vacuumprobe.config import (
    CollisionType,
    PairSpinHypothesis,
    SimulationConfig,
    auau_200gev,
    ee_91gev,
    pp_200gev,
    pp_510gev,
)


@pytest.mark.parametrize("preset, collision_type, sqrt_s", [
    (pp_200gev, CollisionType.PP, 200.0),
    (pp_510gev, CollisionType.PP, 510.0),
    (auau_200gev, CollisionType.HEAVY_ION, 200.0),
    (ee_91gev, CollisionType.EE, 91.2),
])
def test_presets(preset, collision_type, sqrt_s):
    config = preset(n_events=1234, seed=99)
    assert config.collision_type is collision_type
    assert config.sqrt_s == sqrt_s
    assert config.n_events == 1234
    assert config.random_seed == 99


def test_default_config_matches_documented_values():
    """Defaults documented in README's parameter table."""
    config = SimulationConfig()

    assert config.schwinger.string_tension == 1.0
    assert config.schwinger.strangeness_suppression is None
    assert config.schwinger.pt_sigma == 0.32

    assert config.lund.a == 0.68
    assert config.lund.b == 0.98

    assert config.fragmentation.diquark_prob == 0.15
    assert config.fragmentation.strange_baryon_prob == 0.45
    assert config.fragmentation.pair_pt_sigma == 1.6
    assert config.fragmentation.pair_mass_excess_scale == 0.15
    assert config.fragmentation.pair_rapidity_width == 0.5

    assert config.spin.decay_mode == "physical"
    assert config.spin.pair_spin_hypothesis is PairSpinHypothesis.ALIGNED
    assert config.spin.vacuum_spin_correlation == 1.0
    assert config.spin.su6_transfer == 1.0
    assert config.spin.decoherence_scale == 0.8
    assert config.spin.apply_decoherence_at_generation is True
    assert config.spin.feeddown_fraction == 0.25
    assert config.spin.sigma0_depolarization == pytest.approx(1.0 / 9.0)


def test_default_cuts_match_star_selection():
    cuts = SimulationConfig().cuts
    assert cuts.pt_min == 0.5
    assert cuts.pt_max == 5.0
    assert cuts.rapidity_max == 1.0
    assert cuts.short_range_dy == 0.5
    assert cuts.short_range_dphi == pytest.approx(1.047, abs=1e-3)
