"""End-to-end contract tests for the pp analysis chain.

Two seeded pp runs are shared module-wide:

- A small 800-event run for the exact (non-statistical) contracts —
  control-channel f_sig == 0, signal dominance, determinism.
- A 20k-event run for the P windows: the fit error scales as
  3.06/sqrt(N_pairs), so ~6500 short-range signal pairs put the
  (0.03, 0.40) signal window and the |P_long| < 0.15 null at ~4 sigma.
  At 800 events (about 270 short pairs, sigma_P ~ 0.18) those windows
  are inside 1 sigma and any seed can fail them.

The 50k-event physics acceptance anchor stays with the orchestrator.
"""

import numpy as np
import pytest

from vacuumprobe.analysis import AnalysisResult, SpinCorrelationAnalyzer
from vacuumprobe.collisions import CollisionSimulator
from vacuumprobe.config import pp_200gev

N_EVENTS_SMALL = 800
SEED_SMALL = 123
N_EVENTS_LARGE = 20_000
SEED_LARGE = 42


def _run(n_events: int, seed: int) -> AnalysisResult:
    config = pp_200gev(n_events=n_events, seed=seed)
    events = CollisionSimulator(config).generate_events()
    return SpinCorrelationAnalyzer(config).analyze_events(events)


@pytest.fixture(scope="module")
def small_result() -> AnalysisResult:
    return _run(N_EVENTS_SMALL, SEED_SMALL)


@pytest.fixture(scope="module")
def large_result() -> AnalysisResult:
    return _run(N_EVENTS_LARGE, SEED_LARGE)


def test_same_sign_controls_are_pure_combinatorial(small_result):
    """Each vacuum pair yields one Lambda and one Lambda-bar, so the
    same-sign channels have f_sig = 0 by construction — exactly."""
    assert small_result.signal_fraction_short["LL"] == 0.0
    assert small_result.signal_fraction_short["LbarLbar"] == 0.0


def test_llbar_short_range_is_signal_dominated(small_result):
    assert small_result.signal_fraction_short["LLbar"] > 0.5


def test_llbar_short_range_signal_polarization(large_result):
    P_sig, _ = large_result.P_signal_short["LLbar"]
    assert 0.03 < P_sig < 0.40


def test_llbar_long_range_correlation_vanishes(large_result):
    P_long, _ = large_result.P_long["LLbar"]
    assert abs(P_long) < 0.15


def test_pairs_and_kinematics_populated(small_result):
    assert small_result.n_events == N_EVENTS_SMALL
    assert small_result.n_pairs_short["LLbar"] > 10
    assert len(small_result.lambda_pt) > 0
    # All stored candidates passed the STAR-style cuts
    assert small_result.lambda_pt.min() >= 0.5
    assert small_result.lambda_pt.max() <= 5.0
    assert np.abs(small_result.lambda_rapidity).max() <= 1.0


def test_same_seed_rerun_is_deterministic(small_result):
    """Same config/seed run twice in the same process must agree exactly."""
    rerun = _run(N_EVENTS_SMALL, SEED_SMALL)
    for pair_type in SpinCorrelationAnalyzer.PAIR_TYPES:
        assert rerun.n_pairs_short[pair_type] == \
            small_result.n_pairs_short[pair_type]
        assert rerun.P_short[pair_type] == small_result.P_short[pair_type]
        assert np.array_equal(rerun.cos_theta_short[pair_type],
                              small_result.cos_theta_short[pair_type])
