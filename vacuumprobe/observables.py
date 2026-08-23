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

from .config import PairSpinHypothesis
from .particles import ALPHA_LAMBDA, ALPHA_LAMBDA_BAR
from .string_fragmentation import GeneratedParticle


def compute_pair_spin_correlation(
    lambda1: GeneratedParticle,
    lambda2: GeneratedParticle,
    hypothesis: PairSpinHypothesis = PairSpinHypothesis.ALIGNED,
) -> float:
    """Compute the intrinsic spin correlation P_{L1L2} for a Lambda pair.

    Classical polarization-vector model (ALIGNED / UNCORRELATED):
        P = (s1 . s2) / 3
    The factor 1/3 comes from averaging over the random orientation
    of the shared spin axis: parallel unit spins give +1/3, antiparallel
    give -1/3, uncorrelated directions average to 0.

    Quantum SINGLET: the entangled |01>-|10> state anticorrelates the
    daughters perfectly, P = -|s1||s2| — beyond the classical -1/3
    bound. For antiparallel stored vectors s1 . s2 = -|s1||s2|, so this
    is the dot product WITHOUT the classical 1/3 axis average — but only
    for SAME-ORIGIN pairs: two Lambdas from different vacuum
    fluctuations are independent product states (no joint singlet
    exists), so combinatorial pairs always get the classical dot/3.
    """
    s1 = lambda1.spin.polarization_vector
    s2 = lambda2.spin.polarization_vector
    dot = np.dot(s1, s2)
    if hypothesis == PairSpinHypothesis.SINGLET:
        same_origin = (lambda1.origin_pair is not None and
                       lambda1.origin_pair == lambda2.origin_pair)
        if same_origin:
            return float(dot)
    return float(dot / 3.0)


def sample_cos_theta_star(
    lambda1: GeneratedParticle,
    lambda2: GeneratedParticle,
    rng: np.random.Generator,
    hypothesis: PairSpinHypothesis = PairSpinHypothesis.ALIGNED,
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
    P = compute_pair_spin_correlation(lambda1, lambda2, hypothesis)

    # The effective parameter in the distribution
    aP = alpha1 * alpha2 * P
    max_val = 1.0 + abs(aP)

    # Accept-reject sampling from (1/2)(1 + aP * cos(theta*))
    while True:
        cos_ts = 2.0 * rng.random() - 1.0
        prob = 1.0 + aP * cos_ts
        if rng.random() * max_val < prob:
            return cos_ts


def daughter_rest_frame_direction(
    lam: GeneratedParticle,
) -> tuple[np.ndarray, float]:
    """Daughter baryon direction in its parent's rest frame, with norm.

    Per-particle half of `cos_theta_star_from_daughters`, split out so an
    analyzer can compute it once per Lambda instead of once per pair.
    Requires the parent to have been decayed (decay_mode="physical").
    """
    p = lam.daughters[0].boost_to_rest_frame_of(lam.momentum)
    v = p.p3
    return v, np.linalg.norm(v)


def cos_theta_star_from_directions(v1: np.ndarray, n1: float,
                                   v2: np.ndarray, n2: float) -> float:
    """cos(theta*) from two precomputed rest-frame daughter directions."""
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))


def cos_theta_star_from_daughters(
    lambda1: GeneratedParticle,
    lambda2: GeneratedParticle,
) -> float:
    """cos(theta*) from the actual daughter (anti)proton directions.

    Each daughter baryon is boosted from the lab into its own parent's
    rest frame; theta* is the angle between the two resulting directions.
    This is the physical construction of the STAR observable. It samples
    the same distribution as `sample_cos_theta_star` — for decay pdfs
    (1/4pi)(1 + alpha_i P_i . p_hat) the joint distribution of
    t = p_hat_1 . p_hat_2 is exactly (1/2)(1 + alpha1 alpha2 [P1.P2/3] t)
    — but requires the parents to have been decayed (decay_mode="physical").
    """
    v1, n1 = daughter_rest_frame_direction(lambda1)
    v2, n2 = daughter_rest_frame_direction(lambda2)
    return cos_theta_star_from_directions(v1, n1, v2, n2)


def extract_polarization(cos_theta_star_values: np.ndarray,
                         alpha1: float = ALPHA_LAMBDA,
                         alpha2: float = ALPHA_LAMBDA_BAR,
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
