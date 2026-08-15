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
    RawVelocityMoments,
    _as_1d_grid,
    _as_field,
    _validate_pair_factor_input,
    dress_with_isotropic_residual,
)
from .contracts import (
    GalaxyVelocityDispersions,
    HaloPairMoments,
    validate_evaluated_dispersions,
    validate_evaluated_halo_moments,
)
from .integration import _host_center_two_halo_channel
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

    raw = dress_with_isotropic_residual(conditional, residual_variance)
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
    raw = dress_with_isotropic_residual(conditional, residual_variance)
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
) -> OrderedPairVelocityMoments:
    """Reference finite-profile quadrature through second or fourth order.

    The isotropic azimuth is integrated analytically, leaving trapezoidal
    integration in ``y`` and Gauss-Legendre integration in ``mu_y``. Radius
    chunks bound temporary storage to
    ``O(N_field * radius_chunk_size * N_y * N_mu)`` for one streamed mass
    pair, in addition to the cached profile kernels and input tables.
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
            )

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
                "residual_model": "independent_isotropic_gaussian",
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
        ),
        sc=channel(
            "sc",
            pair_kernels.sc,
            dispersions.sigma_s_sq,
            dispersions.sigma_c_sq,
        ),
        ss=channel(
            "ss",
            pair_kernels.ss,
            dispersions.sigma_s_sq,
            dispersions.sigma_s_sq,
        ),
    )
