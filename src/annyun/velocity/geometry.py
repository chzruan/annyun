"""Finite satellite-profile geometry for the two-halo velocity moments.

The reference mode: instead of evaluating halo moments at the observed galaxy
separation, integrate over the satellite offsets, rotating the halo-axis moment
tensors into the galaxy-separation frame. The offset azimuth is analytic, so
what remains is a radial and a polar quadrature per mass pair.

Closure caveat
--------------
``D = n_g**2 (1 + xi_gg)`` holds *identically* on the host-centre path and in
``BinnedHaloModel``, because those share one pair kernel with the real-space
2PCF. These convolved modes do not: they rebuild the pair density by real-space
quadrature while ``galaxy_clustering`` still uses the Fourier route, so the two
agree only to the accuracy of both quadratures -- about a percent in the
package's own cross-check. Treat closure here as a diagnostic that should be
measured, not as an identity.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..ft import interp_along_last_logx
from ..pair_kernels import _TwoHaloPairChannels, _TwoHaloPairKernel
from ..profile_geometry import (
    _IsotropicSatelliteOffsetKernels,
    close_compact_support,
)
from ._algebra import (
    PLACE_DEPENDENT_RESIDUAL_MODEL,
    RawVelocityMoments,
    _as_1d_grid,
    _as_field,
    _validate_pair_factor_input,
    central_to_raw_moments,
    dress_with_isotropic_residual,
)
from .contracts import (
    GalaxyVelocityDispersions,
    HaloPairMoments,
    validate_evaluated_dispersions,
    validate_evaluated_halo_moments,
)
from .integration import (
    _host_center_two_halo_channel,
    _pair_fourth_excess,
    _validate_fourth_excess,
)
from .results import (
    OrderedPairVelocityMoments,
    PairwiseVelocityMoments,
    moments_from_densities,
)


FloatArray = NDArray[np.float64]
_HIGHER_CENTRAL_NAMES = ("c30", "c12", "c40", "c22", "c04")
_HIGHER_RAW_NAMES = ("m30", "m12", "m40", "m22", "m04")


def _interpolate_halo_moments(
    source_r: FloatArray,
    moments: HaloPairMoments,
    target_r: FloatArray,
) -> HaloPairMoments:
    """Interpolate halo moments with the package's bounded log-r policy."""
    fields: dict[str, FloatArray | None] = {
        "m10": interp_along_last_logx(source_r, moments.m10, target_r),
        "c20": interp_along_last_logx(source_r, moments.c20, target_r),
        "c02": interp_along_last_logx(source_r, moments.c02, target_r),
        **{name: None for name in _HIGHER_CENTRAL_NAMES},
    }
    if moments.has_higher_order:
        fields.update(
            {
                name: interp_along_last_logx(
                    source_r,
                    getattr(moments, name),
                    target_r,
                )
                for name in _HIGHER_CENTRAL_NAMES
            }
        )
    return HaloPairMoments(**fields)


def _separation_geometry(
    r: FloatArray,
    y: FloatArray,
    mu_y: FloatArray,
    *,
    tolerance: float,
) -> tuple[FloatArray, FloatArray]:
    """Return halo separation ``R`` and ``dot(R_hat, r_hat)`` safely."""
    r_3d = r[:, None, None]
    y_3d = y[None, :, None]
    mu_3d = mu_y[None, None, :]
    R_sq = r_3d**2 + y_3d**2 - 2.0 * r_3d * y_3d * mu_3d
    scale_sq = np.maximum(r_3d**2 + y_3d**2, 1.0)
    if np.any(R_sq < -tolerance * scale_sq):
        raise ValueError("profile geometry produced a materially negative R^2")
    np.maximum(R_sq, 0.0, out=R_sq)
    np.sqrt(R_sq, out=R_sq)
    R = R_sq
    zero = R == 0.0
    gamma = np.zeros_like(R)
    np.divide(
        r_3d - y_3d * mu_3d,
        R,
        out=gamma,
        where=~zero,
    )
    maximum = float(np.max(np.abs(gamma), initial=0.0))
    if maximum > 1.0 + tolerance:
        raise ValueError(
            f"profile geometry produced |gamma|={maximum:.8g} above unity"
        )
    np.clip(gamma, -1.0, 1.0, out=gamma)
    # R_hat is undefined at R=0. gamma=0 is an explicit harmless convention;
    # the bounded interpolation below requires that configuration to be halo
    # excluded, so its pair weight and every numerator are exactly zero.
    gamma[zero] = 0.0
    return R, gamma


def _interpolate_conditional_fields(
    *,
    R: FloatArray,
    source_r: FloatArray,
    xi: FloatArray,
    fields: Mapping[str, FloatArray],
    tolerance: float,
    context: str,
    log_source_r: FloatArray | None = None,
) -> tuple[FloatArray, dict[str, FloatArray]]:
    """Interpolate conditional fields with explicit excluded-bound handling."""
    R = np.asarray(R, dtype=float)
    source_r = np.asarray(source_r, dtype=float)
    xi = np.asarray(xi, dtype=float)
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")
    if not np.all(np.isfinite(R)) or np.any(R < 0.0):
        raise ValueError(
            f"{context} interpolation radii must be finite and non-negative"
        )
    if (
        source_r.ndim != 1
        or source_r.size < 2
        or not np.all(np.isfinite(source_r))
        or np.any(source_r <= 0.0)
        or np.any(np.diff(source_r) <= 0.0)
    ):
        raise ValueError(
            f"{context} source_r must be a finite, positive, strictly "
            "increasing 1D grid"
        )
    if xi.shape != source_r.shape or not np.all(np.isfinite(xi)):
        raise ValueError(f"{context} xi must be finite and match source_r")
    source_fields: dict[str, FloatArray] = {}
    for name, values in fields.items():
        array = np.asarray(values, dtype=float)
        if array.shape != source_r.shape or not np.all(np.isfinite(array)):
            raise ValueError(
                f"{context} field {name} must be finite and match source_r"
            )
        source_fields[name] = array
    lower_edge = float(source_r[0])
    upper_edge = float(source_r[-1])
    edge_tolerance = 1e-12
    below = R < lower_edge * (1.0 - edge_tolerance)
    above = R > upper_edge * (1.0 + edge_tolerance)
    if np.any(above):
        maximum = float(np.max(R[above]))
        raise ValueError(
            f"{context} requires R={maximum:.6g} beyond the supplied halo "
            f"grid maximum {upper_edge:.6g}; extend transform_r and its inputs"
        )

    lower_pair_factor = 1.0 + float(xi[0])
    if lower_pair_factor < -tolerance:
        raise ValueError(f"{context} has 1 + xi_hh < 0 at the lower R boundary")
    if np.any(below) and lower_pair_factor > tolerance:
        minimum = float(np.min(R[below]))
        raise ValueError(
            f"{context} requires R={minimum:.6g} below the supplied halo grid "
            f"minimum {lower_edge:.6g}, and that boundary is not excluded"
        )

    pair_factor = np.zeros_like(R)
    interpolated = {name: np.zeros_like(R) for name in source_fields}
    inside = ~below
    if np.any(inside):
        bounded_R = np.clip(R[inside], lower_edge, upper_edge)
        log_R = np.log(bounded_R)
        log_source = (
            np.log(source_r) if log_source_r is None else log_source_r
        )
        pair_factor[inside] = 1.0 + np.interp(log_R, log_source, xi)
        for name, values in source_fields.items():
            interpolated[name][inside] = np.interp(
                log_R,
                log_source,
                values,
            )

    scale = max(1.0, float(np.max(np.abs(pair_factor), initial=0.0)))
    minimum_pair = float(np.min(pair_factor, initial=0.0))
    if minimum_pair < -tolerance * scale:
        raise ValueError(
            f"{context} has materially negative 1 + xi_hh ({minimum_pair:.6g})"
        )
    negative = pair_factor < 0.0
    if np.any(negative):
        warnings.warn(
            "roundoff-level negative interpolated 1 + xi_hh was set to zero "
            "after passing numerical_tolerance",
            RuntimeWarning,
            stacklevel=2,
        )
        pair_factor[negative] = 0.0
    return pair_factor, interpolated


def _interpolate_conditional_pair_fields(
    *,
    R: FloatArray,
    source_r: FloatArray,
    xi: FloatArray,
    m10: FloatArray,
    c20: FloatArray,
    c02: FloatArray,
    tolerance: float,
    context: str,
    log_source_r: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Backward-compatible second-order conditional-field adapter."""
    pair_factor, fields = _interpolate_conditional_fields(
        R=R,
        source_r=source_r,
        xi=xi,
        fields={"m10": m10, "c20": c20, "c02": c02},
        tolerance=tolerance,
        context=context,
        log_source_r=log_source_r,
    )
    return pair_factor, fields["m10"], fields["c20"], fields["c02"]


def _halo_moment_fields(moments: HaloPairMoments) -> dict[str, FloatArray]:
    """Return the complete evaluated field mapping for one halo mass pair."""
    fields = {
        "m10": np.asarray(moments.m10, dtype=float),
        "c20": np.asarray(moments.c20, dtype=float),
        "c02": np.asarray(moments.c02, dtype=float),
    }
    if moments.has_higher_order:
        fields.update(
            {
                name: np.asarray(getattr(moments, name), dtype=float)
                for name in _HIGHER_CENTRAL_NAMES
            }
        )
    return fields
def _rotate_axisymmetric_raw_moments(
    moments: RawVelocityMoments,
    gamma: ArrayLike,
    *,
    tolerance: float = 1e-12,
) -> RawVelocityMoments:
    """Rotate halo-axis raw moments to the galaxy-separation frame.

    The offset azimuth is averaged analytically. ``m02``, ``m12``, ``m22``,
    and ``m04`` therefore describe one fixed signed transverse component in
    the galaxy-separation frame. Transverse-plane isotropy supplies
    ``E[v_t1**2 v_t2**2] = m04 / 3`` at fourth order.
    """
    if not isinstance(moments, RawVelocityMoments):
        raise TypeError("moments must be RawVelocityMoments")
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")
    g = np.asarray(gamma, dtype=float)
    if not np.all(np.isfinite(g)):
        raise ValueError("gamma must contain only finite values")
    maximum = float(np.max(np.abs(g), initial=0.0))
    if maximum > 1.0 + tolerance:
        raise ValueError("gamma must lie in [-1, 1]")
    g = np.clip(g, -1.0, 1.0)
    g2 = g**2
    q = 1.0 - g2
    output: dict[str, FloatArray | None] = {
        "m10": g * moments.m10,
        "m20": g2 * moments.m20 + q * moments.m02,
        "m02": moments.m02 + 0.5 * q * (moments.m20 - moments.m02),
        **{name: None for name in _HIGHER_RAW_NAMES},
    }
    if moments.has_higher_order:
        g4 = g2**2
        q2 = q**2
        output.update(
            m30=g**3 * moments.m30 + 3.0 * g * q * moments.m12,
            m12=(
                0.5
                * g
                * (q * moments.m30 + (3.0 * g2 - 1.0) * moments.m12)
            ),
            m40=(
                g4 * moments.m40
                + 6.0 * g2 * q * moments.m22
                + q2 * moments.m04
            ),
            m22=(
                0.5
                * (
                    g2 * q * moments.m40
                    + (1.0 + g2 - 6.0 * g2 * q) * moments.m22
                    + q * (g2 + 1.0 / 3.0) * moments.m04
                )
            ),
            m04=(
                3.0
                / 8.0
                * (
                    q2 * moments.m40
                    + 2.0 * q * (3.0 * g2 + 1.0) * moments.m22
                    + (g4 + 2.0 * g2 / 3.0 + 1.0) * moments.m04
                )
            ),
        )
    return RawVelocityMoments(**output)


def _integrate_offset_field(
    values: FloatArray,
    *,
    mu_weights: FloatArray,
    radial_measure: FloatArray,
    active_y: FloatArray,
) -> FloatArray:
    """Integrate one finite-offset field without an angular product tensor."""
    # matmul contracts the last axis; np.einsum(optimize=True) recomputes its
    # contraction path on every one of the N_M**2 x N_fields calls.
    angular = values @ mu_weights
    angular *= radial_measure[None, :]
    return np.trapezoid(angular, active_y, axis=1)


@dataclass(frozen=True)
class _OffsetPairGeometry:
    """The part of the finite-offset quadrature that no mass pair changes.

    For one radial chunk and one offset kernel, the halo separations ``R``, the
    rotation cosines ``gamma``, the offset measure, and the bracket used to
    interpolate onto ``source_r`` are fixed. Only the tabulated values differ
    from pair to pair -- and from field to field within a pair. Building this
    once turns an ``N_M**2 x N_fields`` pile of ``np.interp`` calls into that
    many gathers.
    """

    active_y: FloatArray
    radial_measure: FloatArray
    gamma: FloatArray
    index: NDArray[np.intp]
    index_upper: NDArray[np.intp]
    offset: FloatArray
    step: FloatArray
    inside: NDArray[np.bool_]
    any_below: bool
    minimum_below: float

    def interpolate(self, values: FloatArray) -> FloatArray:
        """Interpolate a stack of source fields in ``log r``.

        ``values`` is ``(n_field, n_source)`` and the result is
        ``(n_field,) + lattice``. Every field shares the bracket, so one pair of
        gathers serves the whole stack instead of one pair each, and the
        arithmetic is ``np.interp``'s own so this matches the per-field calls it
        replaces bit for bit.

        Radii below the source grid are *not* zeroed here. They are clamped to
        the grid edge, which is finite, and the caller multiplies every field by
        a pair factor that is exactly zero there -- so masking each field
        separately would allocate one lattice per field to no effect.
        """
        lower = values[:, self.index]
        slope = (values[:, self.index_upper] - lower) / self.step
        return slope * self.offset + lower


def _build_offset_pair_geometry(
    *,
    r: FloatArray,
    y: FloatArray,
    kernel_y: FloatArray,
    maximum_y: float,
    mu_y: FloatArray,
    source_r: FloatArray,
    log_source_r: FloatArray,
    tolerance: float,
    context: str,
) -> _OffsetPairGeometry:
    # Same closure rule as the normalization gate: the final partial cell up to
    # the compact-support edge is included, so the kernel this integrates is the
    # one that was validated to integrate to unity.
    active_y, active_kernel = close_compact_support(y, kernel_y, maximum_y)
    if active_y.size < 2:
        raise ValueError(f"{context} offset kernel is unresolved on transform_r")
    R, gamma = _separation_geometry(r, active_y, mu_y, tolerance=tolerance)
    if not np.all(np.isfinite(R)) or np.any(R < 0.0):
        raise ValueError(
            f"{context} interpolation radii must be finite and non-negative"
        )
    lower_edge = float(source_r[0])
    upper_edge = float(source_r[-1])
    edge_tolerance = 1e-12
    below = R < lower_edge * (1.0 - edge_tolerance)
    above = R > upper_edge * (1.0 + edge_tolerance)
    if np.any(above):
        raise ValueError(
            f"{context} requires R={float(np.max(R[above])):.6g} beyond the "
            f"supplied halo grid maximum {upper_edge:.6g}; extend transform_r "
            "and its inputs"
        )
    log_R = np.log(np.clip(R, lower_edge, upper_edge))
    index = np.clip(
        np.searchsorted(log_source_r, log_R) - 1, 0, log_source_r.size - 2
    )
    lower_x = log_source_r[index]
    index_upper = index + 1
    return _OffsetPairGeometry(
        active_y=active_y,
        radial_measure=2.0 * np.pi * active_y**2 * active_kernel,
        gamma=gamma,
        index=index,
        index_upper=index_upper,
        offset=log_R - lower_x,
        step=log_source_r[index_upper] - lower_x,
        inside=~below,
        any_below=bool(np.any(below)),
        minimum_below=float(np.min(R[below])) if np.any(below) else 0.0,
    )


def _validate_conditional_source(
    name: str, values: FloatArray, source_r: FloatArray, context: str
) -> FloatArray:
    array = np.asarray(values, dtype=float)
    if array.shape != source_r.shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{context} field {name} must be finite and match source_r")
    return array


def _integrate_finite_offset_pair(
    *,
    geometry: _OffsetPairGeometry,
    source_r: FloatArray,
    mu_weights: FloatArray,
    xi: FloatArray,
    halo_moments: HaloPairMoments,
    residual_variance: float,
    tolerance: float,
    context: str,
    fourth_excess: float | None = None,
) -> dict[str, FloatArray]:
    xi = _validate_conditional_source("xi", xi, source_r, context)
    moment_fields = _halo_moment_fields(halo_moments)
    stack = np.stack(
        [xi]
        + [
            _validate_conditional_source(name, values, source_r, context)
            for name, values in moment_fields.items()
        ]
    )
    interpolated = geometry.interpolate(stack)
    lower_pair_factor = 1.0 + float(xi[0])
    if lower_pair_factor < -tolerance:
        raise ValueError(f"{context} has 1 + xi_hh < 0 at the lower R boundary")
    if geometry.any_below and lower_pair_factor > tolerance:
        raise ValueError(
            f"{context} requires R={geometry.minimum_below:.6g} below the "
            f"supplied halo grid minimum {float(source_r[0]):.6g}, and that "
            "boundary is not excluded"
        )
    pair_factor = np.where(geometry.inside, 1.0 + interpolated[0], 0.0)
    scale = max(1.0, float(np.max(np.abs(pair_factor), initial=0.0)))
    minimum_pair = float(np.min(pair_factor, initial=0.0))
    if minimum_pair < -tolerance * scale:
        raise ValueError(
            f"{context} has materially negative 1 + xi_hh ({minimum_pair:.6g})"
        )
    negative = pair_factor < 0.0
    if np.any(negative):
        warnings.warn(
            "roundoff-level negative interpolated 1 + xi_hh was set to zero "
            "after passing numerical_tolerance",
            RuntimeWarning,
            stacklevel=2,
        )
        pair_factor[negative] = 0.0

    conditional = {
        name: interpolated[position]
        for position, name in enumerate(moment_fields, start=1)
    }

    def integrate(values: FloatArray) -> FloatArray:
        return _integrate_offset_field(
            values,
            mu_weights=mu_weights,
            radial_measure=geometry.radial_measure,
            active_y=geometry.active_y,
        )

    raw = dress_with_isotropic_residual(conditional, residual_variance, fourth_excess)
    rotated = _rotate_axisymmetric_raw_moments(
        raw,
        geometry.gamma,
        tolerance=tolerance,
    )
    output = {"D": integrate(pair_factor)}
    raw_names = ("m10", "m20", "m02")
    if rotated.has_higher_order:
        raw_names += _HIGHER_RAW_NAMES
    for raw_name in raw_names:
        output[f"J{raw_name[1:]}"] = integrate(
            pair_factor * getattr(rotated, raw_name)
        )
    return output


def _delta_offset_pair_fields(
    *,
    r: FloatArray,
    source_r: FloatArray,
    xi: FloatArray,
    halo_moments: HaloPairMoments,
    residual_variance: float,
    tolerance: float,
    context: str,
    log_source_r: FloatArray | None = None,
    fourth_excess: float | None = None,
) -> dict[str, FloatArray]:
    pair_factor, conditional = _interpolate_conditional_fields(
        R=r,
        source_r=source_r,
        xi=xi,
        fields=_halo_moment_fields(halo_moments),
        tolerance=tolerance,
        context=context,
        log_source_r=log_source_r,
    )
    raw = dress_with_isotropic_residual(conditional, residual_variance, fourth_excess)
    output = {"D": pair_factor}
    raw_names = ("m10", "m20", "m02")
    if raw.has_higher_order:
        raw_names += _HIGHER_RAW_NAMES
    output.update(
        {
            f"J{raw_name[1:]}": pair_factor * getattr(raw, raw_name)
            for raw_name in raw_names
        }
    )
    return output


def convolved_two_halo_velocity_moments(
    *,
    pair_kernels: _TwoHaloPairChannels,
    source_r: ArrayLike,
    xi_hh: ArrayLike,
    halo_moments: HaloPairMoments,
    dispersions: GalaxyVelocityDispersions,
    offset_kernels: _IsotropicSatelliteOffsetKernels,
    tolerance: float,
    mu_order: int = 16,
    radius_chunk_size: int = 4,
    mass_chunk_size: int | None = None,
    maximum_moment_order: int = 2,
    satellite_fourth_excess: ArrayLike | None = None,
) -> OrderedPairVelocityMoments:
    """Reference finite-profile quadrature through second or fourth order.

    The isotropic azimuth is integrated analytically, leaving trapezoidal
    integration in ``y`` and Gauss-Legendre integration in ``mu_y``. Radius
    chunks bound temporary storage to
    ``O(N_field * radius_chunk_size * N_y * N_mu)`` for one streamed mass
    pair, in addition to the cached profile kernels and input tables.

    ``satellite_fourth_excess``, shape ``(N_M,)``: as in
    :func:`two_halo_velocity_moments`. The excess is isotropic, so it is not
    changed by the rotation into the galaxy-separation frame.
    """
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")
    source_r_array = _as_1d_grid("source_r", source_r)
    reference = pair_kernels.cc
    n_mass = reference.logM.size
    shape = (n_mass, n_mass, source_r_array.size)
    xi_array = _validate_pair_factor_input(
        "xi_hh geometry grid",
        _as_field("xi_hh geometry grid", xi_hh, shape),
        tolerance,
    )
    halo_moments = validate_evaluated_halo_moments(
        halo_moments,
        shape=shape,
        tolerance=tolerance,
    )
    maximum_moment_order = int(maximum_moment_order)
    if maximum_moment_order not in {2, 4}:
        raise ValueError("maximum_moment_order must be 2 or 4")
    if maximum_moment_order == 2 and halo_moments.has_higher_order:
        raise NotImplementedError(
            "convolved_second_order rotates moments only through second order; "
            "use profile_geometry='convolved_fourth_order' for higher inputs"
        )
    if maximum_moment_order == 4 and not halo_moments.has_higher_order:
        raise ValueError(
            "fourth-order finite-profile geometry requires all of c30_h, "
            "c12_h, c40_h, c22_h, and c04_h"
        )
    dispersions = validate_evaluated_dispersions(
        dispersions,
        shape=(n_mass,),
        tolerance=tolerance,
    )
    if offset_kernels.n_mass != n_mass:
        raise ValueError("offset kernels use an incompatible mass grid")
    excess_s = _validate_fourth_excess(satellite_fourth_excess, (n_mass,))
    mu_order = int(mu_order)
    radius_chunk_size = int(radius_chunk_size)
    if mu_order < 2:
        raise ValueError("mu_order must be at least 2")
    if radius_chunk_size <= 0:
        raise ValueError("radius_chunk_size must be positive")
    mu_y, mu_weights = np.polynomial.legendre.leggauss(mu_order)
    log_source_r = np.log(source_r_array)
    profile_geometry = (
        "convolved_fourth_order"
        if maximum_moment_order == 4
        else "convolved_second_order"
    )
    density_names = ("D", "J10", "J20", "J02")
    if maximum_moment_order == 4:
        density_names += ("J30", "J12", "J40", "J22", "J04")

    output_moments = _interpolate_halo_moments(
        source_r_array,
        halo_moments,
        reference.r,
    )

    def channel(
        name: str,
        kernel: _TwoHaloPairKernel,
        sigma_1_sq: FloatArray,
        sigma_2_sq: FloatArray,
        excess_1: FloatArray | None = None,
        excess_2: FloatArray | None = None,
    ) -> PairwiseVelocityMoments:
        if name == "cc" or offset_kernels.all_delta():
            return _host_center_two_halo_channel(
                name=name,
                kernel=kernel,
                halo_moments=output_moments,
                sigma_1_sq=sigma_1_sq,
                sigma_2_sq=sigma_2_sq,
                tolerance=tolerance,
                chunk_size=mass_chunk_size,
                assumptions={
                    "profile_geometry": profile_geometry,
                    "offset_geometry": "delta_profile_shortcut",
                },
                excess_1=excess_1,
                excess_2=excess_2,
            )
        has_excess = excess_1 is not None or excess_2 is not None

        totals = {
            name: np.empty(reference.r.size, dtype=float)
            for name in density_names
        }
        for start in range(0, reference.r.size, radius_chunk_size):
            radius = slice(start, min(start + radius_chunk_size, reference.r.size))
            r_chunk = reference.r[radius]
            inner = {
                field_name: np.zeros(
                    (n_mass, r_chunk.size),
                    dtype=float,
                )
                for field_name in totals
            }
            rows = {
                field_name: np.zeros((n_mass, r_chunk.size), dtype=float)
                for field_name in totals
            }
            # cs and sc offsets depend on one mass only, so their separation
            # geometry is shared by every partner mass. Keyed on that mass the
            # cache holds at most N_M entries per chunk; ss returns no key and
            # is rebuilt.
            geometry_cache: dict[int, _OffsetPairGeometry] = {}
            for mass1 in range(n_mass):
                if kernel.weight_1[mass1] == 0.0:
                    continue
                for row in rows.values():
                    row.fill(0.0)
                for mass2 in range(n_mass):
                    if kernel.weight_2[mass2] == 0.0:
                        continue
                    context = f"{name} mass pair ({mass1}, {mass2})"
                    residual = float(sigma_1_sq[mass1] + sigma_2_sq[mass2])
                    excess = None
                    if has_excess:
                        excess = (
                            (0.0 if excess_1 is None else float(excess_1[mass1]))
                            + (0.0 if excess_2 is None else float(excess_2[mass2]))
                        )
                    pair_halo_moments = HaloPairMoments(
                        **{
                            field_name: getattr(halo_moments, field_name)[
                                mass1, mass2
                            ]
                            for field_name in (
                                ("m10", "c20", "c02")
                                + (
                                    _HIGHER_CENTRAL_NAMES
                                    if halo_moments.has_higher_order
                                    else ()
                                )
                            )
                        }
                    )
                    kernel_y = offset_kernels.radial_kernel(name, mass1, mass2)
                    if kernel_y is None:
                        fields = _delta_offset_pair_fields(
                            r=r_chunk,
                            source_r=source_r_array,
                            xi=xi_array[mass1, mass2],
                            halo_moments=pair_halo_moments,
                            residual_variance=residual,
                            tolerance=tolerance,
                            context=context,
                            log_source_r=log_source_r,
                            fourth_excess=excess,
                        )
                    else:
                        reuse_key = offset_kernels.reuse_key(name, mass1, mass2)
                        geometry = (
                            None if reuse_key is None
                            else geometry_cache.get(reuse_key)
                        )
                        if geometry is None:
                            geometry = _build_offset_pair_geometry(
                                r=r_chunk,
                                y=offset_kernels.y,
                                kernel_y=kernel_y,
                                maximum_y=offset_kernels.maximum_offset(
                                    name, mass1, mass2
                                ),
                                mu_y=mu_y,
                                source_r=source_r_array,
                                log_source_r=log_source_r,
                                tolerance=tolerance,
                                context=f"{name} offset geometry",
                            )
                            if reuse_key is not None:
                                geometry_cache[reuse_key] = geometry
                        fields = _integrate_finite_offset_pair(
                            geometry=geometry,
                            source_r=source_r_array,
                            mu_weights=mu_weights,
                            xi=xi_array[mass1, mass2],
                            halo_moments=pair_halo_moments,
                            residual_variance=residual,
                            tolerance=tolerance,
                            context=context,
                            fourth_excess=excess,
                        )
                    pair_mass_weight = (
                        kernel.weight_1[mass1] * kernel.weight_2[mass2]
                    )
                    for field_name, values in fields.items():
                        np.multiply(
                            values,
                            pair_mass_weight,
                            out=rows[field_name][mass2],
                        )

                for field_name, row in rows.items():
                    inner[field_name][mass1] = np.trapezoid(
                        row,
                        reference.logM,
                        axis=0,
                    )

            for field_name, mass1_integral in inner.items():
                totals[field_name][radius] = np.trapezoid(
                    mass1_integral,
                    reference.logM,
                    axis=0,
                )

        return moments_from_densities(
            totals["D"],
            totals["J10"],
            totals["J20"],
            totals["J02"],
            **{
                name: totals.get(name)
                for name in ("J30", "J12", "J40", "J22", "J04")
            },
            tolerance=tolerance,
            r=reference.r,
            pair_channel=name,
            halo_term="2h",
            assumptions={
                "profile_geometry": profile_geometry,
                "offset_azimuth": "analytic",
                "offset_mu_quadrature": f"gauss_legendre_{mu_order}",
                "offset_y_quadrature": "trapezoid_on_transform_r",
                "residual_model": (
                    PLACE_DEPENDENT_RESIDUAL_MODEL
                    if has_excess
                    else "independent_isotropic_gaussian"
                ),
                "maximum_moment_order": maximum_moment_order,
                "transverse_plane_closure": (
                    "E[vt1^2 vt2^2] = m04 / 3"
                    if maximum_moment_order == 4
                    else "not_required"
                ),
            },
        )

    return OrderedPairVelocityMoments(
        cc=channel(
            "cc",
            pair_kernels.cc,
            dispersions.sigma_c_sq,
            dispersions.sigma_c_sq,
        ),
        cs=channel(
            "cs",
            pair_kernels.cs,
            dispersions.sigma_c_sq,
            dispersions.sigma_s_sq,
            excess_2=excess_s,
        ),
        sc=channel(
            "sc",
            pair_kernels.sc,
            dispersions.sigma_s_sq,
            dispersions.sigma_c_sq,
            excess_1=excess_s,
        ),
        ss=channel(
            "ss",
            pair_kernels.ss,
            dispersions.sigma_s_sq,
            dispersions.sigma_s_sq,
            excess_1=excess_s,
            excess_2=excess_s,
        ),
    )


# --------------------------------------------------------------------------- #
# Binned (mass-cell) finite-profile two-halo velocity moments
# --------------------------------------------------------------------------- #

_BINNED_CENTRAL_NAMES = ("m10", "c20", "c02") + _HIGHER_CENTRAL_NAMES


def _fill_inward(values: FloatArray, valid: NDArray[np.bool_], log_r: FloatArray) -> FloatArray:
    """Replace non-VALID cells of one ``(B, B, N_r)`` table by the nearest VALID value along ``r``.

    The filled values are only ever multiplied by a pair factor that is exactly
    zero on those nodes; between the last non-VALID and the first VALID node the
    linear interpolation of the pair factor ramps from zero, and this fill keeps
    the moment finite there instead of leaking NaN into the quadrature.
    """
    out = np.array(values, dtype=float, copy=True)
    n1, n2, _ = out.shape
    for a in range(n1):
        for b in range(a, n1):
            ok = valid[a, b]
            if not np.any(ok):
                out[a, b] = 0.0
            elif not np.all(ok):
                out[a, b] = np.interp(log_r, log_r[ok], out[a, b, ok])
            out[b, a] = out[a, b]
    return out


def convolved_binned_two_halo_channel(
    *,
    name: str,
    r: FloatArray,
    pair_factor: FloatArray,
    valid: NDArray[np.bool_],
    halo_moments: HaloPairMoments,
    weight_1: FloatArray,
    weight_2: FloatArray,
    sigma_1_sq: FloatArray,
    sigma_2_sq: FloatArray,
    offset_kernels: _IsotropicSatelliteOffsetKernels,
    tolerance: float,
    mu_order: int = 16,
    radius_chunk_size: int = 8,
    method: str = "operator",
    operator_cache: bool = True,
    kernel_batch_size: int = 8,
    assumptions: Mapping[str, object] | None = None,
    excess_1: FloatArray | None = None,
    excess_2: FloatArray | None = None,
) -> PairwiseVelocityMoments:
    """Finite-profile two-halo channel on mass-binned tables through fourth order.

    The binned analogue of :func:`convolved_two_halo_velocity_moments`: for
    every mass cell ``(a, b)`` the host-centre pair factor ``1 + xi_ab`` and
    the residual-dressed raw moments, tabulated on ``r`` itself, are read at
    the host separation ``R = |r - y|`` over the isotropic satellite-offset
    kernel of the cell, the axisymmetric moment tensors are rotated from the
    ``R_hat`` frame into the ``r_hat`` frame, and everything is summed with
    the ordered channel weights ``weight_1[a] weight_2[b]``.

    ``pair_factor`` must already be zero on every non-VALID cell (the binned
    model's joint-support convention), so the convolved pair density and the
    moment densities share one support: the channel moments are the ratio
    ``J / D`` over the contributing host pairs, exactly as in the host-centre
    contraction, only now at the right separation. Non-VALID moment entries
    are filled inward with the nearest VALID value before interpolation; they
    multiply a zero pair factor.

    Output nodes whose required host separation ``r + y_max`` exceeds the
    tabulated range keep the host-centre contraction (the finite-offset
    correction there is of relative order ``(y_max / r)**2``); their number is
    reported as ``"host_center_tail_nodes"``. Extend ``r`` past the science
    range by ``2 R_h,max`` to avoid it.

    ``method`` selects the evaluation.  ``"lattice"`` is the reference: every
    cell is interpolated, rotated and integrated on the full ``(r, y, mu)``
    lattice in chunks of ``radius_chunk_size`` output radii.  ``"operator"``
    (default) evaluates the identical sums through the grid-only sparse
    quadrature operator of :mod:`annyun.velocity._binned_offset_operator`
    (piecewise-polynomial interpolants, rotation after the ``mu`` sum, residual
    after the integral); it agrees with the lattice evaluation to roundoff and
    is two to three orders of magnitude faster at production resolution.  The
    operator depends on the grids only and is cached across calls
    (``operator_cache``); ``kernel_batch_size`` bounds its dense intermediate.

    ``excess_1`` and ``excess_2``, shape ``(B,)``: per bin, the excess of the
    first and the second galaxy's own fourth moment over the Gaussian value
    (see :func:`dress_with_isotropic_residual`); ``None`` for Gaussian
    residuals.
    """
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")
    if name not in {"cs", "sc", "ss"}:
        raise ValueError("finite-profile binned channels are cs, sc, or ss")
    if method not in {"lattice", "operator"}:
        raise ValueError("method must be 'lattice' or 'operator'")
    r = _as_1d_grid("r", r)
    n_mass = int(weight_1.size)
    shape = (n_mass, n_mass, r.size)
    pair_factor = _as_field("pair_factor", pair_factor, shape)
    if np.any(pair_factor < -tolerance * max(1.0, float(np.max(np.abs(pair_factor))))):
        raise ValueError("pair_factor must be non-negative")
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != shape:
        raise ValueError(f"valid has shape {valid.shape}; expected {shape}")
    if np.any(pair_factor[~valid] != 0.0):
        raise ValueError("pair_factor must vanish on non-VALID cells (joint support)")
    if not halo_moments.has_higher_order:
        raise ValueError(
            "the binned finite-profile geometry rotates rank-three and rank-four "
            "tensors and requires all of c30, c12, c40, c22, c04"
        )
    if offset_kernels.n_mass != n_mass:
        raise ValueError("offset kernels use an incompatible mass grid")
    mu_order = int(mu_order)
    radius_chunk_size = int(radius_chunk_size)
    if mu_order < 2:
        raise ValueError("mu_order must be at least 2")
    if radius_chunk_size <= 0:
        raise ValueError("radius_chunk_size must be positive")
    weight_1 = _as_field("weight_1", weight_1, (n_mass,))
    weight_2 = _as_field("weight_2", weight_2, (n_mass,))
    sigma_1_sq = _as_field("sigma_1_sq", sigma_1_sq, (n_mass,))
    sigma_2_sq = _as_field("sigma_2_sq", sigma_2_sq, (n_mass,))
    log_r = np.log(r)
    with np.errstate(invalid="ignore"):
        central = {
            field_name: _fill_inward(
                np.asarray(getattr(halo_moments, field_name), dtype=float), valid, log_r
            )
            for field_name in _BINNED_CENTRAL_NAMES
        }
    residual = sigma_1_sq[:, None, None] + sigma_2_sq[None, :, None]
    excess = _pair_fourth_excess(
        _validate_fourth_excess(excess_1, (n_mass,)),
        _validate_fourth_excess(excess_2, (n_mass,)),
    )
    if excess is not None:
        # one value per ordered pair of bins, also when one side has none
        excess = np.broadcast_to(excess, (n_mass, n_mass, 1))
    raw = dress_with_isotropic_residual(central, residual, excess)
    raw_names = ("m10", "m20", "m02") + _HIGHER_RAW_NAMES
    raw_tables = {raw_name: getattr(raw, raw_name) for raw_name in raw_names}
    # Which output nodes can be convolved with the tabulated range?
    y_max_all = max(
        (
            offset_kernels.maximum_offset(name, a, b)
            for a in range(n_mass)
            for b in range(n_mass)
            if weight_1[a] > 0.0 and weight_2[b] > 0.0
        ),
        default=0.0,
    )
    convolvable = r + y_max_all <= float(r[-1]) * (1.0 + 1e-12)
    r_conv = r[convolvable]
    totals = {"D": np.zeros(r.size)}
    totals.update({f"J{raw_name[1:]}": np.zeros(r.size) for raw_name in raw_names})
    # host-centre contraction everywhere first; convolvable nodes are overwritten
    weight = weight_1[:, None, None] * weight_2[None, :, None] * pair_factor
    totals["D"][:] = np.einsum("abr->r", weight)
    for raw_name in raw_names:
        totals[f"J{raw_name[1:]}"][:] = np.einsum("abr,abr->r", weight, raw_tables[raw_name])

    def remove_host_centre(a: int, b: int, cell_weight: float) -> None:
        """Take one cell's host-centre contribution off the convolvable nodes."""
        totals["D"][convolvable] -= cell_weight * pair_factor[a, b][convolvable]
        for raw_name in raw_names:
            totals[f"J{raw_name[1:]}"][convolvable] -= cell_weight * (
                pair_factor[a, b] * raw_tables[raw_name][a, b]
            )[convolvable]

    # Every offset kernel that enters, with the cells (a, b, ordered weight) it
    # serves.  cs/sc: the offset belongs to the satellite side, whose kernel is
    # shared by every partner mass.  ss: kernel, pair factor and tables are all
    # symmetric under a <-> b, so each unordered pair is integrated once with
    # the ordered multiplicity (weight_1 == weight_2 for ss).
    kernels: list[tuple[FloatArray, float, str, list[tuple[int, int, float]]]] = []
    if r_conv.size:
        if name in {"cs", "sc"}:
            satellite_axis = 1 if name == "cs" else 0
            for satellite in range(n_mass):
                if (weight_2 if satellite_axis == 1 else weight_1)[satellite] == 0.0:
                    continue
                masses = (0, satellite) if satellite_axis == 1 else (satellite, 0)
                kernel_y = offset_kernels.radial_kernel(name, *masses)
                if kernel_y is None:
                    continue  # delta profile: host-centre values already in place
                maximum_y = offset_kernels.maximum_offset(name, *masses)
                partners = [
                    m for m in range(n_mass)
                    if (weight_1 if satellite_axis == 1 else weight_2)[m] > 0.0
                ]
                rows = [
                    ((m, satellite, weight_1[m] * weight_2[satellite]) if satellite_axis == 1
                     else (satellite, m, weight_1[satellite] * weight_2[m]))
                    for m in partners
                ]
                kernels.append(
                    (kernel_y, maximum_y, f"{name} offset geometry (satellite bin {satellite})", rows)
                )
        else:
            active = [m for m in range(n_mass) if weight_1[m] > 0.0 and weight_2[m] > 0.0]
            for i, a in enumerate(active):
                for b in active[i:]:
                    kernel_y = offset_kernels.radial_kernel("ss", a, b)
                    if kernel_y is None:
                        continue
                    maximum_y = offset_kernels.maximum_offset("ss", a, b)
                    multiplicity = 1.0 if a == b else 2.0
                    kernels.append(
                        (kernel_y, maximum_y, f"ss offset geometry ({a}, {b})",
                         [(a, b, multiplicity * weight_1[a] * weight_2[b])])
                    )

    if method == "lattice":
        _accumulate_binned_lattice(
            kernels=kernels, r=r, r_conv=r_conv, convolvable=convolvable, log_r=log_r,
            pair_factor=pair_factor, central=central, residual=residual,
            offset_kernels=offset_kernels, mu_order=mu_order,
            radius_chunk_size=radius_chunk_size, tolerance=tolerance, totals=totals,
            raw_names=raw_names, remove_host_centre=remove_host_centre, excess=excess,
        )
        quadrature = "lattice"
    else:
        operator_info = _accumulate_binned_operator(
            kernels=kernels, r=r, convolvable=convolvable, pair_factor=pair_factor,
            central=central, residual=residual, offset_kernels=offset_kernels,
            mu_order=mu_order, radius_chunk_size=radius_chunk_size, tolerance=tolerance,
            totals=totals, raw_names=raw_names, remove_host_centre=remove_host_centre,
            use_cache=operator_cache, kernel_batch_size=kernel_batch_size, excess=excess,
        )
        quadrature = f"factorised_operator ({operator_info})"
    metadata = {
        "profile_geometry": "convolved_fourth_order",
        "satellite_profiles": "finite_offset_convolution",
        "offset_azimuth": "analytic",
        "offset_mu_quadrature": f"gauss_legendre_{mu_order}",
        "offset_y_quadrature": "trapezoid_on_offset_grid",
        "offset_evaluation": quadrature,
        "residual_model": "independent_isotropic_gaussian",
        "maximum_moment_order": 4,
        "transverse_plane_closure": "E[vt1^2 vt2^2] = m04 / 3",
        "moment_support": "joint (pair factor zero on non-VALID cells; moments filled inward for the ramp)",
        "host_center_tail_nodes": int(np.count_nonzero(~convolvable)),
        "host_center_tail_from_mpc_h": (float(r[~convolvable][0]) if np.any(~convolvable) else None),
    }
    if excess is not None:
        metadata["residual_model"] = PLACE_DEPENDENT_RESIDUAL_MODEL
    if assumptions is not None:
        metadata.update(assumptions)
    return moments_from_densities(
        totals["D"],
        totals["J10"],
        totals["J20"],
        totals["J02"],
        **{key: totals[key] for key in ("J30", "J12", "J40", "J22", "J04")},
        tolerance=tolerance,
        r=r,
        pair_channel=name,
        halo_term="2h",
        assumptions=metadata,
    )


def _accumulate_binned_lattice(
    *,
    kernels: list[tuple[FloatArray, float, str, list[tuple[int, int, float]]]],
    r: FloatArray,
    r_conv: FloatArray,
    convolvable: NDArray[np.bool_],
    log_r: FloatArray,
    pair_factor: FloatArray,
    central: dict[str, FloatArray],
    residual: FloatArray,
    offset_kernels: _IsotropicSatelliteOffsetKernels,
    mu_order: int,
    radius_chunk_size: int,
    tolerance: float,
    totals: dict[str, FloatArray],
    raw_names: tuple[str, ...],
    remove_host_centre,
    excess: FloatArray | None = None,
) -> None:
    """Reference evaluation: interpolate, rotate and integrate every cell on the full lattice.

    The residual-dressed *central* moments are what is interpolated onto the
    lattice (the point-grid convolved mode's convention); they are converted
    to raw moments there, then rotated. The pair factor rides along as the
    first row of the stack.
    """
    dressed_central = {
        "m10": central["m10"],
        "c20": central["c20"] + residual,
        "c02": central["c02"] + residual,
        "c30": central["c30"],
        "c12": central["c12"],
        "c40": central["c40"] + 6.0 * residual * central["c20"] + 3.0 * residual**2,
        "c22": central["c22"] + residual * (central["c20"] + central["c02"]) + residual**2,
        "c04": central["c04"] + 6.0 * residual * central["c02"] + 3.0 * residual**2,
    }
    if excess is not None:
        dressed_central["c40"] = dressed_central["c40"] + 3.0 * excess
        dressed_central["c22"] = dressed_central["c22"] + excess
        dressed_central["c04"] = dressed_central["c04"] + 3.0 * excess
    mu_y, mu_weights = np.polynomial.legendre.leggauss(mu_order)
    convolvable_index = np.flatnonzero(convolvable)

    def integrate(geometry: _OffsetPairGeometry, values: FloatArray) -> FloatArray:
        return _integrate_offset_field(
            values,
            mu_weights=mu_weights,
            radial_measure=geometry.radial_measure,
            active_y=geometry.active_y,
        )

    def accumulate(geometry: _OffsetPairGeometry, radius: slice, rows: list[tuple[int, int, float]]) -> None:
        """Integrate a set of cells sharing one geometry; rows = (a, b, weight)."""
        stack = np.stack(
            [pair_factor[a, b] for a, b, _ in rows]
            + [dressed_central[name][a, b] for a, b, _ in rows for name in _BINNED_CENTRAL_NAMES]
        )
        interpolated = geometry.interpolate(stack)
        n_rows = len(rows)
        factors = np.where(geometry.inside[None], interpolated[:n_rows], 0.0)
        np.maximum(factors, 0.0, out=factors)
        fields = interpolated[n_rows:].reshape(
            n_rows, len(_BINNED_CENTRAL_NAMES), *factors.shape[1:]
        )
        for index, (a, b, cell_weight) in enumerate(rows):
            factor = factors[index]
            rotated = _rotate_axisymmetric_raw_moments(
                central_to_raw_moments(**dict(zip(_BINNED_CENTRAL_NAMES, fields[index]))),
                geometry.gamma,
                tolerance=tolerance,
            )
            partial = convolvable_index[radius]
            totals["D"][partial] += cell_weight * integrate(geometry, factor)
            for raw_name in raw_names:
                totals[f"J{raw_name[1:]}"][partial] += cell_weight * integrate(
                    geometry, factor * getattr(rotated, raw_name)
                )

    for kernel_y, maximum_y, context, rows in kernels:
        for start in range(0, r_conv.size, radius_chunk_size):
            radius = slice(start, min(start + radius_chunk_size, r_conv.size))
            geometry = _build_offset_pair_geometry(
                r=r_conv[radius], y=offset_kernels.y, kernel_y=kernel_y, maximum_y=maximum_y,
                mu_y=mu_y, source_r=r, log_source_r=log_r, tolerance=tolerance,
                context=context,
            )
            # remove the host-centre values of these cells on the convolved nodes
            if start == 0:
                for a, b, cell_weight in rows:
                    remove_host_centre(a, b, cell_weight)
            accumulate(geometry, radius, rows)


def _accumulate_binned_operator(
    *,
    kernels: list[tuple[FloatArray, float, str, list[tuple[int, int, float]]]],
    r: FloatArray,
    convolvable: NDArray[np.bool_],
    pair_factor: FloatArray,
    central: dict[str, FloatArray],
    residual: FloatArray,
    offset_kernels: _IsotropicSatelliteOffsetKernels,
    mu_order: int,
    radius_chunk_size: int,
    tolerance: float,
    totals: dict[str, FloatArray],
    raw_names: tuple[str, ...],
    remove_host_centre,
    use_cache: bool,
    kernel_batch_size: int,
    excess: FloatArray | None = None,
) -> str:
    """Factorised evaluation through the grid-only quadrature operator (see the module)."""
    from . import _binned_offset_operator as op

    if not kernels:
        return "no kernels"
    convolvable_rows = np.flatnonzero(convolvable)
    y_cover = 2.0 * float(np.max(offset_kernels.halo_radius, initial=0.0))
    operator = op.offset_quadrature_operator(
        r=r, y=offset_kernels.y, y_cover=y_cover, mu_order=mu_order, tolerance=tolerance,
        radius_chunk_size=max(radius_chunk_size, 16), use_cache=use_cache,
    )
    # kernel weights on the operator's offset nodes, plus the closure node
    kappa = np.empty((operator.n_y, len(kernels)))
    closures: list[tuple[float, float] | None] = []
    for q, (kernel_y, maximum_y, context, _) in enumerate(kernels):
        kappa[:, q], closure = op.kernel_offset_weights(
            offset_kernels.y, kernel_y, maximum_y, operator.n_y, context
        )
        closures.append(closure)
    # per-cell polynomial coefficients of the undressed lattice products
    unique_cells: dict[tuple[int, int], int] = {}
    for _, _, _, rows in kernels:
        for a, b, _ in rows:
            unique_cells.setdefault((a, b), len(unique_cells))
    cell_index = np.asarray(list(unique_cells), dtype=np.intp).reshape(-1, 2)
    polynomials = op.cell_polynomials(
        pair_factor[cell_index[:, 0], cell_index[:, 1]],
        {name: table[cell_index[:, 0], cell_index[:, 1]] for name, table in central.items()},
    )
    kernel_cells = [
        np.asarray([unique_cells[(a, b)] for a, b, _ in rows], dtype=np.intp)
        for _, _, _, rows in kernels
    ]
    integrated = op.integrate_cells(
        operator,
        convolvable_rows=convolvable_rows,
        kappa=kappa,
        closures=closures,
        kernel_cells=kernel_cells,
        polynomials=polynomials,
        rotation=op.rotation_coefficient_tensor(),
        kernel_batch_size=kernel_batch_size,
    )
    # dress with the per-cell residual, weight, and swap for the host-centre values
    pairs = [(a, b, w) for _, _, _, rows in kernels for a, b, w in rows]
    cell_residual = np.asarray([residual[a, b, 0] for a, b, _ in pairs])
    cell_excess = None
    if excess is not None:
        cell_excess = np.asarray([excess[a, b, 0] for a, b, _ in pairs])[:, None]
    densities = op.dress_integrated_densities(integrated, cell_residual[:, None], cell_excess)
    cell_weights = np.asarray([w for _, _, w in pairs])
    for a, b, w in pairs:
        remove_host_centre(a, b, w)
    summed = np.einsum("c,cro->ro", cell_weights, densities)
    for o, key in enumerate(op.OUTPUT_DENSITIES):
        totals[key][convolvable_rows] += summed[:, o]
    return (
        f"nnz={operator.nnz}, n_y={operator.n_y}, kernels={len(kernels)}, "
        f"cells={len(pairs)}, cached={use_cache}"
    )
