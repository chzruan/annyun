"""Moment-matched line-of-sight pairwise velocity PDFs.

The recommended four-moment closure is the normal-inverse-Gaussian (NIG)
distribution.  This follows the validation findings of the companion
``liulu`` streaming-model package: at fixed first four moments NIG provides a
substantially better transferable description of the pairwise-velocity shape
than skew-t around the Fingers-of-God to Kaiser transition.

All velocities use the caller's units.  ``c2``, ``c3``, and ``c4`` are
dimensional central moments in the matching powers of those units.  No
standardized moment is clipped into the NIG feasibility domain.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special

from .velocity import LOSVelocityMoments


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
InvalidMomentPolicy = Literal["raise", "gaussian"]


_KVE_ASYMPTOTIC_MIN = 1.0e6


def _log_kve_one(argument: FloatArray) -> FloatArray:
    """Return ``log(exp(z) * K_1(z))`` for any positive ``z``.

    ``scipy.special.kve`` returns NaN above ``z ~ 1.1e9``, and the NIG argument
    ``alpha * radius`` is of order ``zeta = 9 / (3*gamma2 - 4*gamma1**2)``,
    which diverges exactly as the matched moments approach Gaussian. Evaluating
    the density there is not an edge case: it is what large separations look
    like. Above ``1e6`` the standard large-argument expansion is already exact
    to double precision -- its first neglected term is ``O(1e-19)`` relative --
    so use it and keep the density defined instead of failing.
    """
    z = np.asarray(argument, dtype=float)
    small = z <= _KVE_ASYMPTOTIC_MIN
    exact_argument = np.where(small, z, _KVE_ASYMPTOTIC_MIN)
    series_argument = np.where(small, _KVE_ASYMPTOTIC_MIN, z)
    series = (
        1.0
        + 3.0 / (8.0 * series_argument)
        - 15.0 / (128.0 * series_argument**2)
        + 105.0 / (1024.0 * series_argument**3)
    )
    return np.where(
        small,
        np.log(special.kve(1.0, exact_argument)),
        0.5 * np.log(np.pi / (2.0 * series_argument)) + np.log(series),
    )


def _broadcast_finite(
    names: tuple[str, ...],
    values: tuple[ArrayLike, ...],
) -> dict[str, FloatArray]:
    try:
        arrays = np.broadcast_arrays(
            *(np.asarray(value, dtype=float) for value in values)
        )
    except ValueError as error:
        raise ValueError(
            f"{', '.join(names)} are not broadcast-compatible"
        ) from error
    output = {
        name: np.asarray(array, dtype=float)
        for name, array in zip(names, arrays)
    }
    for name, array in output.items():
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite values")
    return output


@dataclass(frozen=True)
class NIGParameters:
    """Normal-inverse-Gaussian parameters matched to four central moments.

    ``alpha``, ``beta``, ``delta``, and ``location`` use the conventional NIG
    parameterization.  Entries in ``gaussian`` represent the analytic Gaussian
    limit; their NIG parameters are NaN and :func:`nig_pdf` evaluates the
    Gaussian density directly. ``fallback`` identifies an explicitly requested
    Gaussian substitution for moments outside the NIG feasibility domain.
    """

    alpha: FloatArray
    beta: FloatArray
    delta: FloatArray
    location: FloatArray
    mean: FloatArray
    variance: FloatArray
    gamma1: FloatArray
    gamma2: FloatArray
    nig: BoolArray
    gaussian: BoolArray
    fallback: BoolArray

    @property
    def valid(self) -> BoolArray:
        """Mask where either a finite NIG or Gaussian-limit PDF is defined."""
        return self.nig | self.gaussian


def nig_parameters_from_moments(
    *,
    mean: ArrayLike,
    c2: ArrayLike,
    c3: ArrayLike,
    c4: ArrayLike,
    invalid: InvalidMomentPolicy = "raise",
    numerical_tolerance: float = 1e-12,
    gaussian_tolerance: float = 1e-10,
) -> NIGParameters:
    """Match dimensional central moments to NIG parameters analytically.

    The NIG shape is feasible exactly when

    ``gamma2 > (5/3) * gamma1**2``

    for a finite non-Gaussian distribution, where ``gamma1`` is standardized
    skewness and ``gamma2`` is excess kurtosis. The joint zero limit is treated
    as an exact Gaussian. Infeasible moments raise by default; setting
    ``invalid='gaussian'`` requests an explicit first-two-moment fallback and
    records it in :attr:`NIGParameters.fallback`.

    Zero variance is a deterministic delta distribution rather than an NIG or
    Gaussian density and therefore raises a clear error.
    """
    if invalid not in {"raise", "gaussian"}:
        raise ValueError("invalid must be 'raise' or 'gaussian'")
    tolerance = float(numerical_tolerance)
    gaussian_tolerance = float(gaussian_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("numerical_tolerance must be finite and non-negative")
    if not np.isfinite(gaussian_tolerance) or gaussian_tolerance < 0.0:
        raise ValueError("gaussian_tolerance must be finite and non-negative")

    fields = _broadcast_finite(
        ("mean", "c2", "c3", "c4"),
        (mean, c2, c3, c4),
    )
    mean_array = fields["mean"]
    variance = fields["c2"]
    variance_scale = max(
        1.0,
        float(np.max(np.abs(variance), initial=0.0)),
    )
    minimum_variance = float(np.min(variance, initial=0.0))
    if minimum_variance < -tolerance * variance_scale:
        raise ValueError(
            f"c2 contains a materially negative variance ({minimum_variance:.6g})"
        )
    if np.any(variance <= 0.0):
        raise ValueError(
            "NIG moment matching requires c2 > 0; use the deterministic "
            "zero-velocity streaming mode for a delta distribution"
        )

    standard_deviation = np.sqrt(variance)
    gamma1 = fields["c3"] / standard_deviation**3
    gamma2 = fields["c4"] / variance**2 - 3.0
    gaussian = (
        (np.abs(gamma1) <= gaussian_tolerance)
        & (np.abs(gamma2) <= gaussian_tolerance)
    )
    feasibility_boundary = (5.0 / 3.0) * gamma1**2
    shape_scale = np.maximum.reduce(
        (
            np.ones_like(gamma1),
            np.abs(gamma2),
            feasibility_boundary,
        )
    )
    finite_nig = gamma2 > feasibility_boundary + tolerance * shape_scale
    nig = (~gaussian) & finite_nig
    infeasible = ~(gaussian | nig)
    if np.any(infeasible) and invalid == "raise":
        flat_index = int(np.flatnonzero(infeasible)[0])
        bad_gamma1 = float(gamma1.ravel()[flat_index])
        bad_gamma2 = float(gamma2.ravel()[flat_index])
        boundary = float(feasibility_boundary.ravel()[flat_index])
        raise ValueError(
            "LOS moments are outside the finite NIG domain at flat index "
            f"{flat_index}: gamma1={bad_gamma1:.6g}, "
            f"gamma2={bad_gamma2:.6g}, required gamma2 > {boundary:.6g}. "
            "Pass invalid='gaussian' only if an explicit fallback is desired."
        )
    fallback = infeasible & (invalid == "gaussian")
    gaussian = gaussian | fallback

    alpha = np.full(mean_array.shape, np.nan, dtype=float)
    beta = np.full(mean_array.shape, np.nan, dtype=float)
    delta = np.full(mean_array.shape, np.nan, dtype=float)
    location = mean_array.copy()
    if np.any(nig):
        g1 = gamma1[nig]
        g2 = gamma2[nig]
        var = variance[nig]
        denominator = 3.0 * g2 - 4.0 * g1**2
        rho_sq = g1**2 / denominator
        rho = np.sign(g1) * np.sqrt(rho_sq)
        # zeta = delta * sqrt(alpha**2 - beta**2).  The symmetric expression
        # avoids division by gamma1 and is algebraically identical to 9/denom.
        zeta = 9.0 / denominator
        one_minus_rho_sq = 1.0 - rho_sq
        alpha_values = np.sqrt(
            zeta / (var * one_minus_rho_sq**2)
        )
        beta_values = rho * alpha_values
        gamma_values = alpha_values * np.sqrt(one_minus_rho_sq)
        delta_values = zeta / gamma_values
        location_values = mean_array[nig] - (
            delta_values * beta_values / gamma_values
        )
        if (
            not np.all(np.isfinite(alpha_values))
            or not np.all(np.isfinite(beta_values))
            or not np.all(np.isfinite(delta_values))
            or not np.all(np.isfinite(location_values))
            or np.any(alpha_values <= np.abs(beta_values))
            or np.any(delta_values <= 0.0)
        ):
            raise ValueError(
                "NIG moment inversion is numerically singular near the "
                "feasibility boundary"
            )
        alpha[nig] = alpha_values
        beta[nig] = beta_values
        delta[nig] = delta_values
        location[nig] = location_values

    return NIGParameters(
        alpha=alpha,
        beta=beta,
        delta=delta,
        location=location,
        mean=mean_array,
        variance=variance,
        gamma1=gamma1,
        gamma2=gamma2,
        nig=nig,
        gaussian=gaussian,
        fallback=fallback,
    )


def nig_parameters_from_los(
    moments: LOSVelocityMoments,
    *,
    invalid: InvalidMomentPolicy = "raise",
    numerical_tolerance: float = 1e-12,
    gaussian_tolerance: float = 1e-10,
) -> NIGParameters:
    """Match a complete :class:`LOSVelocityMoments` result to NIG parameters."""
    if not isinstance(moments, LOSVelocityMoments):
        raise TypeError("moments must be LOSVelocityMoments")
    if moments.c3 is None or moments.c4 is None:
        raise ValueError("NIG closure requires LOS moments through fourth order")
    return nig_parameters_from_moments(
        mean=moments.mean,
        c2=moments.c2,
        c3=moments.c3,
        c4=moments.c4,
        invalid=invalid,
        numerical_tolerance=numerical_tolerance,
        gaussian_tolerance=gaussian_tolerance,
    )


def gaussian_pdf(
    velocity: ArrayLike,
    *,
    mean: ArrayLike,
    variance: ArrayLike,
) -> FloatArray:
    """Evaluate a Gaussian density with explicit broadcasting and validation."""
    velocity_array, mean_array, variance_array = np.broadcast_arrays(
        np.asarray(velocity, dtype=float),
        np.asarray(mean, dtype=float),
        np.asarray(variance, dtype=float),
    )
    if not np.all(np.isfinite(velocity_array)) or not np.all(np.isfinite(mean_array)):
        raise ValueError("velocity and mean must contain only finite values")
    if not np.all(np.isfinite(variance_array)) or np.any(variance_array <= 0.0):
        raise ValueError("Gaussian variance must be finite and strictly positive")
    standard_deviation = np.sqrt(variance_array)
    standardized = (velocity_array - mean_array) / standard_deviation
    return (
        np.exp(-0.5 * standardized**2)
        / (np.sqrt(2.0 * np.pi) * standard_deviation)
    )


def nig_pdf(velocity: ArrayLike, parameters: NIGParameters) -> FloatArray:
    """Evaluate a moment-matched NIG density, including Gaussian-limit bins."""
    if not isinstance(parameters, NIGParameters):
        raise TypeError("parameters must be NIGParameters")
    try:
        arrays = np.broadcast_arrays(
            np.asarray(velocity, dtype=float),
            parameters.alpha,
            parameters.beta,
            parameters.delta,
            parameters.location,
            parameters.mean,
            parameters.variance,
            parameters.nig,
            parameters.gaussian,
        )
    except ValueError as error:
        raise ValueError("velocity and NIG parameters are not broadcast-compatible") from error
    (
        velocity_array,
        alpha,
        beta,
        delta,
        location,
        mean,
        variance,
        nig_mask,
        gaussian_mask,
    ) = arrays
    if not np.all(np.isfinite(velocity_array)):
        raise ValueError("velocity must contain only finite values")
    output = np.full(velocity_array.shape, np.nan, dtype=float)
    gaussian_bool = gaussian_mask.astype(bool)
    if np.any(gaussian_bool):
        output[gaussian_bool] = gaussian_pdf(
            velocity_array[gaussian_bool],
            mean=mean[gaussian_bool],
            variance=variance[gaussian_bool],
        )
    nig_bool = nig_mask.astype(bool)
    if np.any(nig_bool):
        alpha_values = alpha[nig_bool]
        beta_values = beta[nig_bool]
        delta_values = delta[nig_bool]
        displacement = velocity_array[nig_bool] - location[nig_bool]
        rho_values = beta_values / alpha_values
        root = np.sqrt(1.0 - rho_values**2)
        radius = np.sqrt(delta_values**2 + displacement**2)
        argument = alpha_values * radius
        # The exponent is delta*gamma + beta*(x - mu) - alpha*radius. Written
        # that way it subtracts two terms that are each of order
        # zeta = delta*gamma = 9 / (3*gamma2 - 4*gamma1**2) while their sum is
        # O(1), so it loses precision exactly as the moments approach Gaussian
        # and zeta diverges. The difference is algebraically a square over a
        # sum of positive terms, which cancels nothing and holds at any zeta:
        #     alpha * (delta*root + rho*d - sqrt(delta**2 + d**2))
        #   = -alpha * (d*root - rho*delta)**2
        #     / (rho*d + delta*root + sqrt(delta**2 + d**2))
        exponent = -alpha_values * (displacement * root - rho_values * delta_values) ** 2 / (
            rho_values * displacement + delta_values * root + radius
        )
        # log(exp(z) K_1(z)) - z is the underflow-safe way to write log K_1,
        # and the exponent above already absorbed the -z.
        log_density = (
            np.log(alpha_values)
            + np.log(delta_values)
            - np.log(np.pi)
            + exponent
            + _log_kve_one(argument)
            - np.log(radius)
        )
        output[nig_bool] = np.exp(log_density)
    if not np.all(np.isfinite(output)) or np.any(output < 0.0):
        raise ValueError("NIG density evaluation produced invalid values")
    return output
