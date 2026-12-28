"""One-halo and host-centre two-halo integration over the shared pair kernel.

Both use the same mass-resolved ordered-pair kernels as the real-space 2PCF, so
the pair-density closure ``D = n_g**2 (1 + xi_gg)`` holds by construction
rather than by agreement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..pair_kernels import (
    _OneHaloPairChannels,
    _OneHaloPairKernel,
    _TwoHaloPairChannels,
    _TwoHaloPairKernel,
)
from ._algebra import (
    PLACE_DEPENDENT_RESIDUAL_MODEL,
    dress_with_isotropic_residual,
    isotropic_gaussian_pair_densities,
)
from .contracts import (
    GalaxyVelocityDispersions,
    HaloPairMoments,
    validate_evaluated_dispersions,
    validate_evaluated_halo_moments,
)
from .results import (
    OrderedPairVelocityMoments,
    PairwiseVelocityMoments,
    _zero_moments,
    moments_from_densities,
)


if TYPE_CHECKING:
    from ..radial_shape import OneHaloShapeMoments

FloatArray = NDArray[np.float64]
_HIGHER_CENTRAL_NAMES = ("c30", "c12", "c40", "c22", "c04")
_HIGHER_RAW_NAMES = ("m30", "m12", "m40", "m22", "m04")


def one_halo_velocity_moments(
    *,
    pair_kernels: _OneHaloPairChannels,
    dispersions: GalaxyVelocityDispersions,
    tolerance: float,
    include_higher_order: bool = True,
    satellite_shape: OneHaloShapeMoments | None = None,
) -> OrderedPairVelocityMoments:
    """Integrate one-halo moments through the shared real-space pair kernels.

    The supplied kernels already contain ``dn/dlog10M``, the HOD's actual
    ``NcNs`` or ``NsNs_minus_1`` factorial moment, and the existing satellite
    profile or satellite-profile self-convolution.  ``cs`` and ``sc`` are
    integrated as distinct ordered channels; their equal kernels reproduce
    the real-space auto-correlation factor of two only when both are summed.
    When ``include_higher_order`` is true, the Gaussian fourth moments
    integrate the mass-dependent pair variance squared inside each kernel.

    ``satellite_shape`` (:mod:`annyun.radial_shape`) is for satellites whose
    variance depends on their place in the halo, ``sigma_s_sq`` being its mean
    over a halo's satellites: the pair variance and its square are then
    averaged over the pairs at each separation, mass by mass. The residuals
    stay isotropic, so radial and transverse moments remain equal.
    """
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")
    kernels = {
        name: getattr(pair_kernels, name) for name in ("cs", "sc", "ss")
    }
    reference = pair_kernels.cs
    for name, kernel in kernels.items():
        if not np.array_equal(kernel.logM, reference.logM):
            raise ValueError(f"{name} pair kernel uses an incompatible logM grid")
        if not np.array_equal(kernel.r, reference.r):
            raise ValueError(f"{name} pair kernel uses an incompatible r grid")
    dispersions = validate_evaluated_dispersions(
        dispersions,
        shape=(reference.logM.size,),
        tolerance=tolerance,
    )

    if satellite_shape is not None:
        expected = reference.mass_weight.shape
        for field_name in ("central_satellite", "satellite_mean", "satellite_square", "satellite_product"):
            if np.shape(getattr(satellite_shape, field_name)) != expected:
                raise ValueError(
                    f"satellite_shape.{field_name} must have shape {expected}"
                )

    def channel(
        name: str,
        kernel: _OneHaloPairKernel,
        pair_variance: FloatArray,
    ) -> PairwiseVelocityMoments:
        if satellite_shape is None:
            variance_field = np.broadcast_to(
                pair_variance[:, None],
                kernel.mass_weight.shape,
            )
            variance_sq_field = variance_field**2 if include_higher_order else None
        else:
            variance_field, variance_sq_field = satellite_shape.pair_variance_moments(
                name, dispersions.sigma_c_sq, dispersions.sigma_s_sq
            )
        integration_fields: dict[str, ArrayLike | None] = {
            "D": None,
            "J20": variance_field,
        }
        if include_higher_order:
            integration_fields["J22"] = variance_sq_field
        densities = kernel.integrate_many(
            integration_fields,
            # The existing finite-window profile convolution can ring below
            # zero. Preserve that signed additive component for exact 2PCF
            # closure, and define normalized moments only where D > 0.
            validate_pair_density=False,
        )
        gaussian = isotropic_gaussian_pair_densities(
            densities["D"],
            densities["J20"],
            densities.get("J22") if include_higher_order else None,
        )
        return moments_from_densities(
            densities["D"],
            gaussian["J10"],
            gaussian["J20"],
            gaussian["J02"],
            **{
                name: gaussian[name]
                for name in ("J30", "J12", "J40", "J22", "J04")
                if name in gaussian
            },
            tolerance=tolerance,
            allow_signed_density=True,
            r=kernel.r,
            pair_channel=name,
            halo_term="1h",
            assumptions={
                "residual_model": "independent_isotropic_gaussian",
                "halo_bulk_velocity": "cancels_within_host",
                "maximum_moment_order": 4 if include_higher_order else 2,
                **(
                    {}
                    if satellite_shape is None
                    else {
                        "residual_model": PLACE_DEPENDENT_RESIDUAL_MODEL,
                        "satellite_radial_shape": satellite_shape.radial_shape,
                    }
                ),
            },
        )

    sigma_cs_sq = dispersions.sigma_c_sq + dispersions.sigma_s_sq
    sigma_ss_sq = 2.0 * dispersions.sigma_s_sq
    cs = channel("cs", pair_kernels.cs, sigma_cs_sq)
    sc = channel("sc", pair_kernels.sc, sigma_cs_sq)
    ss = channel("ss", pair_kernels.ss, sigma_ss_sq)
    cc = _zero_moments(
        cs.D,
        tolerance,
        r=reference.r,
        pair_channel="cc",
        include_higher_order=include_higher_order,
    )
    return OrderedPairVelocityMoments(cc=cc, cs=cs, sc=sc, ss=ss)


def _pair_fourth_excess(
    excess_1: FloatArray | None,
    excess_2: FloatArray | None,
    mass1: slice = slice(None),
) -> FloatArray | None:
    """``excess_1[M1] + excess_2[M2]`` in ``(M1, M2, 1)`` layout; ``None`` when neither galaxy has one."""
    if excess_1 is None and excess_2 is None:
        return None
    first = 0.0 if excess_1 is None else np.asarray(excess_1, dtype=float)[mass1, None, None]
    second = 0.0 if excess_2 is None else np.asarray(excess_2, dtype=float)[None, :, None]
    return first + second


@dataclass
class _HostCenterRawMoments:
    """Dress a whole M1 chunk of halo moments once, for all raw fields.

    The pair kernel asks for one field at a time, and every field needs the
    same residual, ``c20_g``, ``c02_g`` and fourth-order intermediates, so
    recomputing them per field repeated the work up to nine times over
    ``(chunk, N_M, N_r)`` arrays. The integrator evaluates all fields of a
    chunk consecutively, so a single-chunk memo is enough.
    """

    halo_moments: HaloPairMoments
    sigma_1_sq: FloatArray
    sigma_2_sq: FloatArray
    excess_1: FloatArray | None = None
    excess_2: FloatArray | None = None
    _chunk: tuple[int, int] | None = None
    _values: dict[str, FloatArray] | None = None

    def fields(self, mass1: slice) -> dict[str, FloatArray]:
        key = (mass1.start, mass1.stop)
        if self._chunk != key or self._values is None:
            names = ("m10", "c20", "c02")
            if self.halo_moments.has_higher_order:
                names += _HIGHER_CENTRAL_NAMES
            central = {
                name: getattr(self.halo_moments, name)[mass1] for name in names
            }
            residual = (
                self.sigma_1_sq[mass1, None, None]
                + self.sigma_2_sq[None, :, None]
            )
            raw = dress_with_isotropic_residual(
                central,
                residual,
                _pair_fourth_excess(self.excess_1, self.excess_2, mass1),
            )
            raw_names = ("m10", "m20", "m02")
            if raw.has_higher_order:
                raw_names += _HIGHER_RAW_NAMES
            self._values = {name: getattr(raw, name) for name in raw_names}
            self._chunk = key
        return self._values


@dataclass(frozen=True)
class _HostCenterRawMomentField:
    """One raw moment of a shared, chunk-memoized host-centre dressing."""

    kind: str
    source: _HostCenterRawMoments

    def mass1_chunk(self, mass1: slice) -> FloatArray:
        values = self.source.fields(mass1)
        if self.kind not in values:
            raise ValueError(
                f"raw-moment field {self.kind!r} requires higher halo moments"
            )
        return values[self.kind]


def _host_center_two_halo_channel(
    *,
    name: str,
    kernel: _TwoHaloPairKernel,
    halo_moments: HaloPairMoments,
    sigma_1_sq: FloatArray,
    sigma_2_sq: FloatArray,
    tolerance: float,
    chunk_size: int | None,
    assumptions: Mapping[str, object] | None = None,
    excess_1: FloatArray | None = None,
    excess_2: FloatArray | None = None,
) -> PairwiseVelocityMoments:
    dressing = _HostCenterRawMoments(
        halo_moments, sigma_1_sq, sigma_2_sq, excess_1, excess_2
    )
    fields = {
        "D": None,
        "J10": _HostCenterRawMomentField("m10", dressing),
        "J20": _HostCenterRawMomentField("m20", dressing),
        "J02": _HostCenterRawMomentField("m02", dressing),
    }
    if halo_moments.has_higher_order:
        fields.update(
            {
                density_name: _HostCenterRawMomentField(raw_name, dressing)
                for density_name, raw_name in zip(
                    ("J30", "J12", "J40", "J22", "J04"),
                    _HIGHER_RAW_NAMES,
                )
            }
        )
    densities = kernel.integrate_actual_many(fields, chunk_size=chunk_size)
    metadata = {
        "profile_geometry": "host_center",
        "satellite_profiles": "pair_weight_only",
        "residual_model": "independent_isotropic_gaussian",
        "maximum_moment_order": 4 if halo_moments.has_higher_order else 2,
    }
    if excess_1 is not None or excess_2 is not None:
        metadata["residual_model"] = PLACE_DEPENDENT_RESIDUAL_MODEL
    if assumptions is not None:
        metadata.update(assumptions)
    return moments_from_densities(
        densities["D"],
        densities["J10"],
        densities["J20"],
        densities["J02"],
        **{
            name: densities.get(name)
            for name in ("J30", "J12", "J40", "J22", "J04")
        },
        tolerance=tolerance,
        r=kernel.r,
        pair_channel=name,
        halo_term="2h",
        assumptions=metadata,
    )


def _validate_fourth_excess(
    values: ArrayLike | None, shape: tuple[int, ...]
) -> FloatArray | None:
    """A per-mass excess of a galaxy's own fourth moment: finite, of the given shape, ``None`` passed through."""
    if values is None:
        return None
    array = np.asarray(values, dtype=float)
    if array.shape != shape:
        raise ValueError(
            f"satellite_fourth_excess has shape {array.shape}; expected {shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("satellite_fourth_excess must contain only finite values")
    return array


def two_halo_velocity_moments(
    *,
    pair_kernels: _TwoHaloPairChannels,
    halo_moments: HaloPairMoments,
    dispersions: GalaxyVelocityDispersions,
    tolerance: float,
    profile_geometry: str = "host_center",
    chunk_size: int | None = None,
    satellite_fourth_excess: ArrayLike | None = None,
) -> OrderedPairVelocityMoments:
    """Integrate ordered two-halo moments in the host-centre approximation.

    Satellite profiles affect the shared mass-pair weights.  In this initial
    fast mode the conditional halo moments are evaluated at ``R = r`` with
    ``R_hat = r_hat``. The optional third-/fourth-order halo fields are dressed
    and mixed through raw moments. Finite-profile rotation is provided by the
    separate convolved second- and fourth-order reference modes.

    ``satellite_fourth_excess``, shape ``(N_M,)``, is for satellites whose own
    velocity is isotropic but not Gaussian (a variance that depends on their
    place in the halo): ``E[v_x**4] / 3 - sigma_s**4`` at each mass. It enters
    the fourth moments only; see :func:`dress_with_isotropic_residual`.
    """
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")
    if profile_geometry != "host_center":
        raise ValueError("profile_geometry must be 'host_center'")

    kernels = {
        name: getattr(pair_kernels, name) for name in ("cc", "cs", "sc", "ss")
    }
    reference = pair_kernels.cc
    for name, kernel in kernels.items():
        if not np.array_equal(kernel.logM, reference.logM):
            raise ValueError(f"{name} pair kernel uses an incompatible logM grid")
        if not np.array_equal(kernel.r, reference.r):
            raise ValueError(f"{name} pair kernel uses an incompatible r grid")
    expected = (reference.logM.size, reference.logM.size, reference.r.size)
    halo_moments = validate_evaluated_halo_moments(
        halo_moments,
        shape=expected,
        tolerance=tolerance,
    )
    dispersions = validate_evaluated_dispersions(
        dispersions,
        shape=(reference.logM.size,),
        tolerance=tolerance,
    )
    excess_s = _validate_fourth_excess(
        satellite_fourth_excess, (reference.logM.size,)
    )

    return OrderedPairVelocityMoments(
        cc=_host_center_two_halo_channel(
            name="cc",
            kernel=pair_kernels.cc,
            halo_moments=halo_moments,
            sigma_1_sq=dispersions.sigma_c_sq,
            sigma_2_sq=dispersions.sigma_c_sq,
            tolerance=tolerance,
            chunk_size=chunk_size,
        ),
        cs=_host_center_two_halo_channel(
            name="cs",
            kernel=pair_kernels.cs,
            halo_moments=halo_moments,
            sigma_1_sq=dispersions.sigma_c_sq,
            sigma_2_sq=dispersions.sigma_s_sq,
            tolerance=tolerance,
            chunk_size=chunk_size,
            excess_2=excess_s,
        ),
        sc=_host_center_two_halo_channel(
            name="sc",
            kernel=pair_kernels.sc,
            halo_moments=halo_moments,
            sigma_1_sq=dispersions.sigma_s_sq,
            sigma_2_sq=dispersions.sigma_c_sq,
            tolerance=tolerance,
            chunk_size=chunk_size,
            excess_1=excess_s,
        ),
        ss=_host_center_two_halo_channel(
            name="ss",
            kernel=pair_kernels.ss,
            halo_moments=halo_moments,
            sigma_1_sq=dispersions.sigma_s_sq,
            sigma_2_sq=dispersions.sigma_s_sq,
            tolerance=tolerance,
            chunk_size=chunk_size,
            excess_1=excess_s,
            excess_2=excess_s,
        ),
    )
