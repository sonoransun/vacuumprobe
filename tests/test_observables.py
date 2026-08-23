"""Closure tests for polarization extraction from cos(theta*) samples."""

import numpy as np

from vacuumprobe.observables import extract_polarization
from vacuumprobe.particles import ALPHA_LAMBDA, ALPHA_LAMBDA_BAR

N_SAMPLES = 200_000


def _sample_cos_theta_star(P: float, n: int,
                           rng: np.random.Generator) -> np.ndarray:
    """Accept-reject sampling of (1/2)(1 + alpha1*alpha2*P*cos) on [-1, 1].

    Independent of the package's own samplers so the fit is tested
    against a from-first-principles realization of the distribution.
    """
    a = ALPHA_LAMBDA * ALPHA_LAMBDA_BAR * P
    out = np.empty(0)
    while out.size < n:
        x = rng.uniform(-1.0, 1.0, size=2 * n)
        u = rng.random(2 * n)
        out = np.concatenate([out, x[u * (1.0 + abs(a)) < 1.0 + a * x]])
    return out[:n]


def test_extract_polarization_closure_at_p02():
    rng = np.random.default_rng(11)
    cts = _sample_cos_theta_star(0.2, N_SAMPLES, rng)
    P_hat, P_err = extract_polarization(cts, ALPHA_LAMBDA, ALPHA_LAMBDA_BAR)
    # Expected statistical error ~ 3.06/sqrt(N) ~ 0.007
    assert 0.0 < P_err < 0.02
    assert abs(P_hat - 0.2) < 4.0 * P_err


def test_extract_polarization_null_at_p0():
    rng = np.random.default_rng(17)
    cts = rng.uniform(-1.0, 1.0, size=N_SAMPLES)
    P_hat, P_err = extract_polarization(cts, ALPHA_LAMBDA, ALPHA_LAMBDA_BAR)
    assert 0.0 < P_err < 0.02
    assert abs(P_hat) < 4.0 * P_err


def test_extract_polarization_too_few_values():
    P_hat, P_err = extract_polarization(np.array([0.1, -0.2]))
    assert (P_hat, P_err) == (0.0, 1.0)
