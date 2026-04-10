"""
Observable computation: spin correlation extraction from angular distributions.

The primary observable is the relative polarization P_{Lambda1,Lambda2},
extracted from the angular distribution of Lambda decay products:

    (1/N) dN/d(cos theta*) = (1/2)[1 + alpha_1 * alpha_2 * P_{L1L2} * cos(theta*)]

where theta* is the opening angle between the daughter proton directions
in their respective parent Lambda rest frames.

The pair spin correlation P_{L1L2} depends on:
- Whether the pair originates from the same vacuum qq-bar fluctuation
- The spin transfer from quark to hadron (SU(6): 100%)
- Feed-down depolarization (Sigma0 -> Lambda)
- Quantum decoherence with pair separation
"""

from __future__ import annotations

import numpy as np
from scipy import optimize

from .kinematics import FourVector, delta_r, delta_phi
from .particles import LAMBDA, LAMBDA_BAR, PROTON, ANTIPROTON, PI_MINUS, PI_PLUS
from .spin import SpinState
from .string_fragmentation import GeneratedParticle


def compute_pair_spin_correlation(
    lambda1: GeneratedParticle,
    lambda2: GeneratedParticle,
) -> float:
    """Compute the intrinsic spin correlation P_{L1L2} for a Lambda pair.

    For pairs from the same vacuum ss-bar fluctuation:
        P = (P1_magnitude * P2_magnitude) * cos(angle_between_spins) / 3

    The factor 1/3 comes from averaging over the random orientation
    of the shared spin axis relative to the measurement plane.

    For parallel spins (same direction): P = |P1|*|P2|/3
    For antiparallel: P = -|P1|*|P2|/3
    For uncorrelated (random directions): P -> 0
    """
    s1 = lambda1.spin.polarization_vector
    s2 = lambda2.spin.polarization_vector
    dot = np.dot(s1, s2)
    return dot / 3.0


def sample_cos_theta_star(
    lambda1: GeneratedParticle,
    lambda2: GeneratedParticle,
    rng: np.random.Generator,
) -> float:
    """Sample cos(theta*) from the pair angular distribution.

    The angular distribution of the opening angle theta* between
    decay proton directions is:

        dN/d(cos theta*) = (1/2)[1 + alpha1 * alpha2 * P_{L1L2} * cos(theta*)]

    This is sampled directly using accept-reject, which properly
    encodes the spin correlation information into the observable.

    For same-origin pairs with correlated spins, P is nonzero
    and the distribution has a slope. For uncorrelated pairs,
    P = 0 and the distribution is flat.
    """
    # Get decay parameters
    lam1_data = lambda1.particle_data
    lam2_data = lambda2.particle_data
    alpha1 = lam1_data.decay_channels[0].alpha
    alpha2 = lam2_data.decay_channels[0].alpha

    # Compute the pair spin correlation
    P = compute_pair_spin_correlation(lambda1, lambda2)

    # The effective parameter in the distribution
    aP = alpha1 * alpha2 * P
    max_val = 1.0 + abs(aP)

    # Accept-reject sampling from (1/2)(1 + aP * cos(theta*))
    while True:
        cos_ts = 2.0 * rng.random() - 1.0
        prob = 1.0 + aP * cos_ts
        if rng.random() * max_val < prob:
            return cos_ts


def extract_polarization(cos_theta_star_values: np.ndarray,
                         alpha1: float = 0.747,
                         alpha2: float = -0.757,
                         n_bins: int = 20) -> tuple[float, float]:
    """Extract P_{Lambda1,Lambda2} from the cos(theta*) distribution.

    Fits: (1/N) dN/d(cos theta*) = (1/2)[1 + alpha1*alpha2*P*cos(theta*)]

    Args:
        cos_theta_star_values: Array of cos(theta*) values.
        alpha1: Decay asymmetry of first Lambda.
        alpha2: Decay asymmetry of second Lambda.
        n_bins: Number of bins for the histogram.

    Returns:
        (P, P_uncertainty): Extracted polarization and its statistical error.
    """
    if len(cos_theta_star_values) < 10:
        return 0.0, 1.0

    # Bin the data
    counts, edges = np.histogram(cos_theta_star_values, bins=n_bins, range=(-1, 1))
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_width = edges[1] - edges[0]

    # Normalize to probability density
    total = counts.sum()
    if total == 0:
        return 0.0, 1.0
    density = counts / (total * bin_width)
    density_err = np.sqrt(np.maximum(counts, 1)) / (total * bin_width)

    # Fit: f(x) = (1/2)(1 + alpha1*alpha2*P*x)
    alpha_product = alpha1 * alpha2

    def model(x, P):
        return 0.5 * (1.0 + alpha_product * P * x)

    try:
        popt, pcov = optimize.curve_fit(
            model, centers, density, p0=[0.0],
            sigma=density_err, absolute_sigma=True,
        )
        P = popt[0]
        P_err = np.sqrt(pcov[0, 0])
    except (RuntimeError, ValueError):
        # Fallback: analytic slope extraction
        # <cos theta*> = alpha1*alpha2*P/3 for the distribution
        # So P = 3 * <cos theta*> / (alpha1*alpha2)
        mean_ct = np.mean(cos_theta_star_values)
        n = len(cos_theta_star_values)
        std_ct = np.std(cos_theta_star_values) / np.sqrt(n)
        if abs(alpha_product) > 1e-10:
            P = 3.0 * mean_ct / alpha_product
            P_err = 3.0 * std_ct / abs(alpha_product)
        else:
            P, P_err = 0.0, 1.0

    return float(P), float(P_err)


def angular_distribution_histogram(cos_theta_star_values: np.ndarray,
                                   n_bins: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the normalized angular distribution histogram.

    Returns:
        (bin_centers, density, density_errors)
    """
    counts, edges = np.histogram(cos_theta_star_values, bins=n_bins, range=(-1, 1))
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_width = edges[1] - edges[0]
    total = counts.sum()
    if total == 0:
        return centers, np.zeros_like(centers), np.zeros_like(centers)
    density = counts / (total * bin_width)
    errors = np.sqrt(np.maximum(counts, 1)) / (total * bin_width)
    return centers, density, errors
