"""Vectorized NFW radial sampler via analytic inverse CDF.

Used by `populate_hod` to draw satellite radii from the NFW profile.
"""

import numpy as np


def _mu(x):
    """NFW mass profile: μ(x) = ln(1+x) − x/(1+x). x must be ≥ 0."""
    x = np.asarray(x, dtype=float)
    return np.log1p(x) - x / (1.0 + x)


def _mu_prime(x):
    """Derivative dμ/dx = x / (1+x)^2."""
    return x / (1.0 + x) ** 2


def sample_nfw_radius(u, c, R_h, n_iters=10, tol=1e-12):
    """Draw NFW radii given U(0,1) variates and per-sample (c, R_h).

    Parameters
    ----------
    u   : (N,) array of uniform variates in [0, 1].
    c   : (N,) array of per-sample concentrations.
    R_h : (N,) array of per-sample halo radii.

    Returns
    -------
    r   : (N,) array of radii, satisfying 0 ≤ r ≤ R_h elementwise.

    Notes
    -----
    Solves μ(x) = u·μ(c) on x ∈ [0, c] via bracketed Newton iteration,
    then r = x · R_h / c. Endpoints u=0 and u=1 are enforced exactly.

    The initial guess uses x₀ = exp(u·μ(c)) − 1, which exploits the
    approximation μ(x) ≈ ln(1+x). This provides a near-solution starting
    point across all concentrations, allowing convergence in ~10 iterations.
    A [lo, hi] bracket is maintained to guard against Newton overshoots;
    if a Newton step exits the bracket, bisection is used instead.
    """
    u = np.asarray(u, dtype=float)
    c = np.asarray(c, dtype=float)
    R_h = np.asarray(R_h, dtype=float)

    target = u * _mu(c)

    # Initial guess: invert the dominant term mu(x) ≈ ln(1+x)
    # => x ≈ exp(target) - 1. Clip to [0, c] to stay in bracket.
    x = np.clip(np.expm1(target), 0.0, c)

    # Maintain bracket [lo, hi] where mu(lo) <= target <= mu(hi).
    lo = np.zeros_like(u)
    hi = c.copy()

    # Only iterate on interior points (u=0 and u=1 are handled exactly below).
    interior = (u > 0.0) & (u < 1.0)

    for _ in range(n_iters):
        diff = _mu(x) - target
        mp = _mu_prime(x)

        # Newton step.
        x_new = x - diff / np.where(mp > 0.0, mp, 1.0)

        # Shrink bracket using current x.
        hi = np.where(interior & (diff > 0.0), np.minimum(hi, x), hi)
        lo = np.where(interior & (diff < 0.0), np.maximum(lo, x), lo)

        # Accept Newton step if it stays within bracket; otherwise bisect.
        in_bracket = (x_new >= lo) & (x_new <= hi)
        x_bisect = 0.5 * (lo + hi)
        x = np.where(interior, np.where(in_bracket, x_new, x_bisect), x)

        if np.all(np.abs(diff[interior]) < tol * np.maximum(_mu(c[interior]), 1e-300)):
            break

    # Enforce endpoints exactly.
    x = np.where(u <= 0.0, 0.0, x)
    x = np.where(u >= 1.0, c, x)

    return x * R_h / c
