"""Pairwise galaxy velocity-moment data contracts and result containers.

The canonical halo-pair array layout is ``(M1, M2, r)``, matching
``HaloModel.xi_hh``.  The baseline galaxy model writes a galaxy velocity as
the host-halo bulk velocity plus a zero-mean, independent, isotropic Gaussian
residual.  Gaussianity is not needed below second order, but the independence
and isotropy assumptions are part of this module's public contract.

Pairs are ordered from object 1 to object 2, so ``r_vec = x_2 - x_1`` and
``delta_v = v_2 - v_1``; coherent infall normally gives ``m10 < 0``. ``v_t``
is one signed transverse component. Distances and masses follow ``HaloModel``
(``Mpc/h`` and ``log10(M / (M_sun/h))``); velocity units are user-selected and
must be consistent across halo moments and residual variances.

Tabulated adapters require the exact ``HaloModel`` grids.  They deliberately
do not interpolate or extrapolate.  Callable halo-moment fields receive
broadcast-ready arguments with shapes ``(1, 1, N_r)``, ``(N_M, 1, 1)``, and
``(1, N_M, 1)`` for ``r``, ``logM1``, and ``logM2``, respectively, and must
return the explicit canonical shape ``(N_M, N_M, N_r)``.

The default two-halo implementation uses ``profile_geometry="host_center"``:
satellite profiles affect the shared pair weights, while halo moments are
evaluated at the observed separation with ``R = r`` and ``R_hat = r_hat``.
The optional ``"convolved_second_order"`` reference mode integrates finite
isotropic satellite offsets and radial/transverse rotations through second
order. ``"convolved_fourth_order"`` uses the same pair quadrature and adds the
analytic azimuth-averaged rank-three and rank-four tensor rotations.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .ft import interp_along_last_logx
from .pair_kernels import (
    _OneHaloPairChannels,
    _OneHaloPairKernel,
    _TwoHaloPairChannels,
    _TwoHaloPairKernel,
)
from .profile_geometry import _IsotropicSatelliteOffsetKernels

if TYPE_CHECKING:
    from .streaming import GalaxyStreamingModel


FloatArray = NDArray[np.float64]
HaloMomentFunction = Callable[[FloatArray, FloatArray, FloatArray], ArrayLike]
MassVarianceFunction = Callable[[FloatArray], ArrayLike]
_HIGHER_CENTRAL_NAMES = ("c30", "c12", "c40", "c22", "c04")
_HIGHER_RAW_NAMES = ("m30", "m12", "m40", "m22", "m04")


def _as_1d_grid(
    name: str,
    value: ArrayLike,
    *,
    minimum_size: int = 2,
) -> FloatArray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or array.size < minimum_size:
        raise ValueError(
            f"{name} must be a 1D array with at least {minimum_size} entries"
        )
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(np.diff(array) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing")
    return array


def _as_field(name: str, value: ArrayLike, shape: tuple[int, ...]) -> FloatArray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}; expected {shape}")
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _require_same_grid(name: str, supplied: FloatArray, requested: ArrayLike) -> None:
    requested_array = np.asarray(requested, dtype=float)
    compatible = (
        supplied.shape == requested_array.shape
        and np.allclose(supplied, requested_array, rtol=1e-12, atol=0.0)
    )
    if not compatible:
        raise ValueError(
            f"tabulated {name} grid is incompatible with the HaloModel grid; "
            "interpolation and extrapolation are disabled"
        )


@dataclass(frozen=True)
class HaloPairMoments:
    """Evaluated conditional halo-pair moments in ``(M1, M2, r)`` layout."""

    m10: FloatArray
    c20: FloatArray
    c02: FloatArray
    c30: FloatArray | None = None
    c12: FloatArray | None = None
    c40: FloatArray | None = None
    c22: FloatArray | None = None
    c04: FloatArray | None = None

    @property
    def has_higher_order(self) -> bool:
        """Whether the complete third-/fourth-order set is available."""
        present = [getattr(self, name) is not None for name in _HIGHER_CENTRAL_NAMES]
        if any(present) and not all(present):
            raise ValueError(
                "higher halo moments must provide all of c30, c12, c40, c22, c04"
            )
        return all(present)


@runtime_checkable
class HaloPairMomentProvider(Protocol):
    """Protocol for conditional halo-pair moment providers."""

    def evaluate(self, *, r: ArrayLike, logM: ArrayLike) -> HaloPairMoments:
        """Evaluate moments on the requested ``r`` and ``logM`` grids."""


@dataclass(frozen=True)
class TabulatedHaloPairMoments:
    """Halo-pair moments tabulated on explicit ``r`` and ``logM`` grids.

    Parameters
    ----------
    r : array_like, shape (N_r,)
        Pair-separation grid in comoving Mpc/h.
    logM : array_like, shape (N_M,)
        Base-10 halo-mass coordinate ``log10(M / (M_sun/h))``.
    m10, c20, c02 : array_like, shape (N_M, N_M, N_r)
        Conditional halo-centre moments.  Velocity units are user-defined but
        must be consistent; conventionally these are km/s and (km/s)^2.
    c30, c12, c40, c22, c04 : array_like, optional
        Complete optional third-/fourth-order central-moment set in the same
        layout. Partial higher-order sets are rejected.
    """

    r: FloatArray
    logM: FloatArray
    m10: FloatArray
    c20: FloatArray
    c02: FloatArray
    c30: FloatArray | None = None
    c12: FloatArray | None = None
    c40: FloatArray | None = None
    c22: FloatArray | None = None
    c04: FloatArray | None = None

    def __post_init__(self) -> None:
        r = _as_1d_grid("r", self.r)
        logM = _as_1d_grid("logM", self.logM)
        shape = (logM.size, logM.size, r.size)
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "logM", logM)
        for name in ("m10", "c20", "c02"):
            object.__setattr__(self, name, _as_field(name, getattr(self, name), shape))
        higher_present = [
            getattr(self, name) is not None for name in _HIGHER_CENTRAL_NAMES
        ]
        if any(higher_present) and not all(higher_present):
            raise ValueError(
                "higher halo moment tables must provide all of "
                "c30, c12, c40, c22, c04"
            )
        if all(higher_present):
            for name in _HIGHER_CENTRAL_NAMES:
                object.__setattr__(
                    self,
                    name,
                    _as_field(name, getattr(self, name), shape),
                )

    def evaluate(self, *, r: ArrayLike, logM: ArrayLike) -> HaloPairMoments:
        """Return the tables after requiring exact grid compatibility."""
        _require_same_grid("r", self.r, r)
        _require_same_grid("logM", self.logM, logM)
        return HaloPairMoments(
            **{
                name: getattr(self, name)
                for name in ("m10", "c20", "c02", *_HIGHER_CENTRAL_NAMES)
            }
        )


@dataclass(frozen=True)
class CallableHaloPairMoments:
    """Adapter for vectorized callable halo-pair moment fields.

    The five higher-order callables are optional as a group. A provider that
    supplies only ``m10``, ``c20``, and ``c02`` remains fully supported.
    """

    m10: HaloMomentFunction
    c20: HaloMomentFunction
    c02: HaloMomentFunction
    c30: HaloMomentFunction | None = None
    c12: HaloMomentFunction | None = None
    c40: HaloMomentFunction | None = None
    c22: HaloMomentFunction | None = None
    c04: HaloMomentFunction | None = None

    def evaluate(self, *, r: ArrayLike, logM: ArrayLike) -> HaloPairMoments:
        """Evaluate callables in canonical ``(M1, M2, r)`` layout."""
        r_array = _as_1d_grid("r", r)
        logM_array = _as_1d_grid("logM", logM)
        shape = (logM_array.size, logM_array.size, r_array.size)
        r_arg = r_array[None, None, :]
        m1_arg = logM_array[:, None, None]
        m2_arg = logM_array[None, :, None]
        fields = {
            name: _as_field(name, function(r_arg, m1_arg, m2_arg), shape)
            for name, function in (
                ("m10", self.m10),
                ("c20", self.c20),
                ("c02", self.c02),
            )
        }
        higher_present = [
            getattr(self, name) is not None for name in _HIGHER_CENTRAL_NAMES
        ]
        if any(higher_present) and not all(higher_present):
            raise ValueError(
                "higher halo moment callables must provide all of "
                "c30, c12, c40, c22, c04"
            )
        if all(higher_present):
            for name in _HIGHER_CENTRAL_NAMES:
                function = getattr(self, name)
                fields[name] = _as_field(
                    name,
                    function(r_arg, m1_arg, m2_arg),
                    shape,
                )
        return HaloPairMoments(**fields)


@dataclass(frozen=True)
class GalaxyVelocityDispersions:
    """Evaluated one-dimensional central and satellite residual variances."""

    sigma_c_sq: FloatArray
    sigma_s_sq: FloatArray


@runtime_checkable
class GalaxyVelocityDispersionProvider(Protocol):
    """Protocol for galaxy residual-velocity variance providers."""

    def evaluate(self, *, logM: ArrayLike) -> GalaxyVelocityDispersions:
        """Evaluate one-dimensional variances on ``logM``."""


@dataclass(frozen=True)
class TabulatedGalaxyVelocityDispersions:
    """Residual variances tabulated on an explicit base-10 mass grid."""

    logM: FloatArray
    sigma_c_sq: FloatArray
    sigma_s_sq: FloatArray

    def __post_init__(self) -> None:
        logM = _as_1d_grid("logM", self.logM)
        shape = (logM.size,)
        object.__setattr__(self, "logM", logM)
        for name in ("sigma_c_sq", "sigma_s_sq"):
            object.__setattr__(self, name, _as_field(name, getattr(self, name), shape))

    def evaluate(self, *, logM: ArrayLike) -> GalaxyVelocityDispersions:
        """Return the tables after requiring exact grid compatibility."""
        _require_same_grid("logM", self.logM, logM)
        return GalaxyVelocityDispersions(
            sigma_c_sq=self.sigma_c_sq,
            sigma_s_sq=self.sigma_s_sq,
        )


@dataclass(frozen=True)
class CallableGalaxyVelocityDispersions:
    """Adapter for callable central and satellite residual variances."""

    sigma_c_sq: MassVarianceFunction
    sigma_s_sq: MassVarianceFunction

    def evaluate(self, *, logM: ArrayLike) -> GalaxyVelocityDispersions:
        """Evaluate both variance functions on the requested mass grid."""
        logM_array = _as_1d_grid("logM", logM, minimum_size=1)
        shape = (logM_array.size,)
        return GalaxyVelocityDispersions(
            sigma_c_sq=_as_field(
                "sigma_c_sq", self.sigma_c_sq(logM_array), shape
            ),
            sigma_s_sq=_as_field(
                "sigma_s_sq", self.sigma_s_sq(logM_array), shape
            ),
        )


@dataclass(frozen=True)
class DirectGalaxyVelocityDispersions:
    """Adapter for variance arrays or callables supplied directly to a model.

    Array inputs are interpreted on the requested ``HaloModel.logM`` grid and
    must have its exact one-dimensional shape.  Callable inputs receive that
    grid and must return the same explicit shape.
    """

    sigma_c_sq: ArrayLike | MassVarianceFunction
    sigma_s_sq: ArrayLike | MassVarianceFunction

    def evaluate(self, *, logM: ArrayLike) -> GalaxyVelocityDispersions:
        """Evaluate callable fields and validate direct array fields."""
        logM_array = _as_1d_grid("logM", logM, minimum_size=1)
        shape = (logM_array.size,)

        def evaluate_one(
            name: str, value: ArrayLike | MassVarianceFunction
        ) -> FloatArray:
            evaluated = value(logM_array) if callable(value) else value
            return _as_field(name, evaluated, shape)

        return GalaxyVelocityDispersions(
            sigma_c_sq=evaluate_one("sigma_c_sq", self.sigma_c_sq),
            sigma_s_sq=evaluate_one("sigma_s_sq", self.sigma_s_sq),
        )


@dataclass(frozen=True)
class GaussianVelocityBias:
    """Gaussian central/satellite velocity bias from user-supplied ``sigma_vir``.

    Parameters
    ----------
    sigma_vir : array_like or callable
        One-dimensional halo velocity dispersion on the ``HaloModel.logM``
        grid.  A callable receives ``logM`` and must return shape ``(N_M,)``.
        The virial dispersion is never calculated internally.
    alpha_c, alpha_s : float
        Non-negative central and satellite velocity-bias amplitudes.  The
        returned residual variances are ``(alpha_X * sigma_vir)**2``.
    """

    sigma_vir: ArrayLike | MassVarianceFunction
    alpha_c: float = 0.0
    alpha_s: float = 1.0

    def __post_init__(self) -> None:
        for name in ("alpha_c", "alpha_s"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)

    def evaluate(self, *, logM: ArrayLike) -> GalaxyVelocityDispersions:
        """Evaluate residual variances on the requested base-10 mass grid."""
        logM_array = _as_1d_grid("logM", logM, minimum_size=1)
        values = self.sigma_vir(logM_array) if callable(self.sigma_vir) else self.sigma_vir
        sigma_vir = _as_field("sigma_vir", values, logM_array.shape)
        if np.any(sigma_vir < 0.0):
            raise ValueError("sigma_vir must be non-negative")
        return GalaxyVelocityDispersions(
            sigma_c_sq=(self.alpha_c * sigma_vir) ** 2,
            sigma_s_sq=(self.alpha_s * sigma_vir) ** 2,
        )


@dataclass(frozen=True)
class CentralVelocityMoments:
    """Central radial/transverse moments with zero transverse mean."""

    m10: FloatArray
    c20: FloatArray
    c02: FloatArray
    c30: FloatArray | None = None
    c12: FloatArray | None = None
    c40: FloatArray | None = None
    c22: FloatArray | None = None
    c04: FloatArray | None = None

    @property
    def has_higher_order(self) -> bool:
        present = [getattr(self, name) is not None for name in _HIGHER_CENTRAL_NAMES]
        if any(present) and not all(present):
            raise ValueError(
                "central moments must provide all of c30, c12, c40, c22, c04"
            )
        return all(present)


@dataclass(frozen=True)
class RawVelocityMoments:
    """Raw radial/transverse moments with zero transverse mean."""

    m10: FloatArray
    m20: FloatArray
    m02: FloatArray
    m30: FloatArray | None = None
    m12: FloatArray | None = None
    m40: FloatArray | None = None
    m22: FloatArray | None = None
    m04: FloatArray | None = None

    @property
    def has_higher_order(self) -> bool:
        present = [getattr(self, name) is not None for name in _HIGHER_RAW_NAMES]
        if any(present) and not all(present):
            raise ValueError(
                "raw moments must provide all of m30, m12, m40, m22, m04"
            )
        return all(present)


def _broadcast_moments(
    names: tuple[str, ...],
    values: tuple[ArrayLike, ...],
) -> dict[str, FloatArray]:
    try:
        arrays = np.broadcast_arrays(
            *(np.asarray(value, dtype=float) for value in values)
        )
    except ValueError as error:
        raise ValueError(
            f"moment fields {', '.join(names)} are not broadcast-compatible"
        ) from error
    return {name: np.asarray(array, dtype=float) for name, array in zip(names, arrays)}


def central_to_raw_moments(
    *,
    m10: ArrayLike,
    c20: ArrayLike,
    c02: ArrayLike,
    c30: ArrayLike | None = None,
    c12: ArrayLike | None = None,
    c40: ArrayLike | None = None,
    c22: ArrayLike | None = None,
    c04: ArrayLike | None = None,
) -> RawVelocityMoments:
    """Convert central to raw moments, broadcasting every supplied field."""
    optional = (c30, c12, c40, c22, c04)
    if any(value is not None for value in optional) and not all(
        value is not None for value in optional
    ):
        raise ValueError(
            "higher central moments must provide all of c30, c12, c40, c22, c04"
        )
    names = ("m10", "c20", "c02")
    values: tuple[ArrayLike, ...] = (m10, c20, c02)
    if all(value is not None for value in optional):
        names += _HIGHER_CENTRAL_NAMES
        values += optional
    fields = _broadcast_moments(names, values)
    mu = fields["m10"]
    output: dict[str, FloatArray | None] = {
        "m10": mu,
        "m20": fields["c20"] + mu**2,
        "m02": fields["c02"],
        **{name: None for name in _HIGHER_RAW_NAMES},
    }
    if len(names) > 3:
        output.update(
            m30=fields["c30"] + 3.0 * mu * fields["c20"] + mu**3,
            m12=fields["c12"] + mu * fields["c02"],
            m40=(
                fields["c40"]
                + 4.0 * mu * fields["c30"]
                + 6.0 * mu**2 * fields["c20"]
                + mu**4
            ),
            m22=(
                fields["c22"]
                + 2.0 * mu * fields["c12"]
                + mu**2 * fields["c02"]
            ),
            m04=fields["c04"],
        )
    return RawVelocityMoments(**output)


def raw_to_central_moments(
    *,
    m10: ArrayLike,
    m20: ArrayLike,
    m02: ArrayLike,
    m30: ArrayLike | None = None,
    m12: ArrayLike | None = None,
    m40: ArrayLike | None = None,
    m22: ArrayLike | None = None,
    m04: ArrayLike | None = None,
) -> CentralVelocityMoments:
    """Convert raw to central moments, broadcasting every supplied field."""
    optional = (m30, m12, m40, m22, m04)
    if any(value is not None for value in optional) and not all(
        value is not None for value in optional
    ):
        raise ValueError(
            "higher raw moments must provide all of m30, m12, m40, m22, m04"
        )
    names = ("m10", "m20", "m02")
    values: tuple[ArrayLike, ...] = (m10, m20, m02)
    if all(value is not None for value in optional):
        names += _HIGHER_RAW_NAMES
        values += optional
    fields = _broadcast_moments(names, values)
    mu = fields["m10"]
    output: dict[str, FloatArray | None] = {
        "m10": mu,
        "c20": fields["m20"] - mu**2,
        "c02": fields["m02"],
        **{name: None for name in _HIGHER_CENTRAL_NAMES},
    }
    if len(names) > 3:
        output.update(
            c30=fields["m30"] - 3.0 * mu * fields["m20"] + 2.0 * mu**3,
            c12=fields["m12"] - mu * fields["m02"],
            c40=(
                fields["m40"]
                - 4.0 * mu * fields["m30"]
                + 6.0 * mu**2 * fields["m20"]
                - 3.0 * mu**4
            ),
            c22=(
                fields["m22"]
                - 2.0 * mu * fields["m12"]
                + mu**2 * fields["m02"]
            ),
            c04=fields["m04"],
        )
    return CentralVelocityMoments(**output)


@dataclass(frozen=True)
class PairwiseVelocityMoments:
    """Pair density, raw moment densities, and normalized moments.

    Every available ``Jpq`` is accumulated before any normalization. The
    optional higher-order fields are present as a complete group. ``valid``
    is true exactly where ``D > 0``; normalized
    moments are NaN elsewhere.  An additive one-halo component can retain
    signed finite-window Hankel ringing from the existing profile kernel so
    that its raw sum remains identical to the real-space 2PCF decomposition.
    Such non-positive component bins are marked invalid; actual two-halo and
    total pair densities are required to be non-negative.
    """

    D: FloatArray
    J10: FloatArray
    J20: FloatArray
    J02: FloatArray
    m10: FloatArray
    m20: FloatArray
    m02: FloatArray
    c20: FloatArray
    c02: FloatArray
    valid: NDArray[np.bool_]
    J30: FloatArray | None = None
    J12: FloatArray | None = None
    J40: FloatArray | None = None
    J22: FloatArray | None = None
    J04: FloatArray | None = None
    m30: FloatArray | None = None
    m12: FloatArray | None = None
    m40: FloatArray | None = None
    m22: FloatArray | None = None
    m04: FloatArray | None = None
    c30: FloatArray | None = None
    c12: FloatArray | None = None
    c40: FloatArray | None = None
    c22: FloatArray | None = None
    c04: FloatArray | None = None
    r: FloatArray | None = None
    pair_channel: str = "combined"
    halo_term: str = "combined"
    assumptions: Mapping[str, object] = field(default_factory=dict)

    @property
    def pair_density(self) -> FloatArray:
        """Alias for the raw pair density ``D``."""
        return self.D

    @property
    def j10(self) -> FloatArray:
        """Lower-case alias for ``J10``."""
        return self.J10

    @property
    def j20(self) -> FloatArray:
        """Lower-case alias for ``J20``."""
        return self.J20

    @property
    def j02(self) -> FloatArray:
        """Lower-case alias for ``J02``."""
        return self.J02

    @property
    def j30(self) -> FloatArray | None:
        """Lower-case alias for ``J30``."""
        return self.J30

    @property
    def j12(self) -> FloatArray | None:
        """Lower-case alias for ``J12``."""
        return self.J12

    @property
    def j40(self) -> FloatArray | None:
        """Lower-case alias for ``J40``."""
        return self.J40

    @property
    def j22(self) -> FloatArray | None:
        """Lower-case alias for ``J22``."""
        return self.J22

    @property
    def j04(self) -> FloatArray | None:
        """Lower-case alias for ``J04``."""
        return self.J04

    @property
    def has_higher_order(self) -> bool:
        """Whether all third-/fourth-order raw and central fields exist."""
        names = (
            "J30", "J12", "J40", "J22", "J04",
            "m30", "m12", "m40", "m22", "m04",
            "c30", "c12", "c40", "c22", "c04",
        )
        present = [getattr(self, name) is not None for name in names]
        if any(present) and not all(present):
            raise ValueError("higher-order result fields are incomplete")
        return all(present)

    def project_los(
        self,
        mu_los: ArrayLike,
        *,
        standardized: bool = False,
    ) -> LOSVelocityMoments:
        """Project this result onto a one-dimensional line of sight."""
        return project_los_moments(self, mu_los, standardized=standardized)


@dataclass(frozen=True)
class OrderedPairVelocityMoments:
    """Velocity moments for the four ordered galaxy pair channels."""

    cc: PairwiseVelocityMoments
    cs: PairwiseVelocityMoments
    sc: PairwiseVelocityMoments
    ss: PairwiseVelocityMoments

    def channel(self, name: str) -> PairwiseVelocityMoments:
        """Return one ordered ``cc``, ``cs``, ``sc``, or ``ss`` channel."""
        if name not in {"cc", "cs", "sc", "ss"}:
            raise ValueError("pair channel must be one of cc, cs, sc, ss")
        return getattr(self, name)

    def combine(
        self,
        *names: str,
        tolerance: float = 1e-12,
        allow_signed_density: bool | None = None,
    ) -> PairwiseVelocityMoments:
        """Combine selected ordered channels at raw-density level.

        Repeated names are rejected to protect ordered-channel bookkeeping
        from accidental double counting.
        """
        if not names:
            raise ValueError("at least one pair channel is required")
        if len(set(names)) != len(names):
            raise ValueError("pair channels must not be repeated")
        components = tuple(self.channel(name) for name in names)
        if allow_signed_density is None:
            allow_signed_density = all(
                component.halo_term == "1h" for component in components
            )
        return combine_moment_densities(
            *components,
            tolerance=tolerance,
            allow_signed_density=allow_signed_density,
        )

    def combined_cs_sc(
        self,
        *,
        tolerance: float = 1e-12,
        allow_signed_density: bool | None = None,
    ) -> PairwiseVelocityMoments:
        """Return the ordered auto-sample sum ``cs + sc`` exactly once each."""
        return self.combine(
            "cs",
            "sc",
            tolerance=tolerance,
            allow_signed_density=allow_signed_density,
        )

    def total(
        self,
        *,
        tolerance: float = 1e-12,
        allow_signed_density: bool | None = None,
    ) -> PairwiseVelocityMoments:
        """Return the raw-density sum of all four ordered channels."""
        return self.combine(
            "cc",
            "cs",
            "sc",
            "ss",
            tolerance=tolerance,
            allow_signed_density=allow_signed_density,
        )


@dataclass(frozen=True)
class GalaxyVelocityMomentsResult:
    """All-pair galaxy moments with one-/two-halo channel decompositions.

    The primary all-galaxy result is available directly through
    :attr:`pair_density`, :attr:`m10`, :attr:`c20`, and :attr:`c02`, matching
    the flat result style of :class:`annyun.result.ClusteringResult`. The
    underlying :attr:`total` object and ordered channel containers remain
    available for raw-density bookkeeping and research workflows.
    """

    r: FloatArray
    n_c: float
    n_s: float
    n_g: float
    one_halo: OrderedPairVelocityMoments
    two_halo: OrderedPairVelocityMoments
    channels: OrderedPairVelocityMoments
    total: PairwiseVelocityMoments
    profile_geometry: str = "host_center"
    assumptions: Mapping[str, object] = field(default_factory=dict)
    numerical_tolerance: float = 1e-12

    @property
    def pair_density(self) -> FloatArray:
        """All-pair density ``D = n_g**2 * (1 + xi_gg)``."""
        return self.total.D

    @property
    def valid(self) -> NDArray[np.bool_]:
        """Mask where the all-pair density is positive."""
        return self.total.valid

    @property
    def m10(self) -> FloatArray:
        """All-pair mean radial relative velocity."""
        return self.total.m10

    @property
    def c20(self) -> FloatArray:
        """All-pair radial velocity variance."""
        return self.total.c20

    @property
    def c02(self) -> FloatArray:
        """All-pair variance of one signed transverse component."""
        return self.total.c02

    @property
    def c30(self) -> FloatArray | None:
        """All-pair radial third central moment, when supplied by the halo model."""
        return self.total.c30

    @property
    def c12(self) -> FloatArray | None:
        """All-pair mixed third central moment, when available."""
        return self.total.c12

    @property
    def c40(self) -> FloatArray | None:
        """All-pair radial fourth central moment, when available."""
        return self.total.c40

    @property
    def c22(self) -> FloatArray | None:
        """All-pair mixed fourth central moment, when available."""
        return self.total.c22

    @property
    def c04(self) -> FloatArray | None:
        """All-pair transverse fourth central moment, when available."""
        return self.total.c04

    def project_los(
        self,
        mu_los: ArrayLike,
        *,
        standardized: bool = False,
    ) -> LOSVelocityMoments:
        """Project the all-pair result onto the line of sight."""
        return self.total.project_los(mu_los, standardized=standardized)

    def streaming_model(
        self,
        *,
        velocity_per_distance: float,
        pdf_model: str = "nig",
        decomposition: str = "ordered_channels",
        **kwargs: object,
    ) -> GalaxyStreamingModel:
        """Construct the native redshift-space streaming model.

        ``velocity_per_distance`` uses the velocity moments' units per
        ``Mpc/h``. For moments in km/s this is conventionally ``a H(z) / h``.
        NIG is the recommended four-moment closure, following the validation
        findings of the companion ``liulu`` streaming-model package.
        """
        from .streaming import GalaxyStreamingModel

        return GalaxyStreamingModel(
            self,
            velocity_per_distance=velocity_per_distance,
            pdf_model=pdf_model,
            decomposition=decomposition,
            **kwargs,
        )

    def channel(
        self,
        name: str,
        *,
        halo_term: str = "combined",
    ) -> PairwiseVelocityMoments:
        """Return an ordered channel from one halo, two halo, or their sum."""
        source = self._halo_term_channels(halo_term)
        return source.channel(name)

    def combined_cs_sc(
        self,
        *,
        halo_term: str = "combined",
    ) -> PairwiseVelocityMoments:
        """Return ``cs + sc`` for the requested halo contribution."""
        source = self._halo_term_channels(halo_term)
        return source.combined_cs_sc(tolerance=self.numerical_tolerance)

    def total_one_halo(self) -> PairwiseVelocityMoments:
        """Return all ordered one-halo channels combined from raw densities."""
        return self.one_halo.total(
            tolerance=self.numerical_tolerance,
            allow_signed_density=True,
        )

    def total_two_halo(self) -> PairwiseVelocityMoments:
        """Return all ordered two-halo channels combined from raw densities."""
        return self.two_halo.total(tolerance=self.numerical_tolerance)

    def all_pairs(self) -> PairwiseVelocityMoments:
        """Return the cached all-channel, one-plus-two-halo galaxy moments."""
        return self.total

    def _halo_term_channels(self, halo_term: str) -> OrderedPairVelocityMoments:
        if halo_term == "1h":
            return self.one_halo
        if halo_term == "2h":
            return self.two_halo
        if halo_term == "combined":
            return self.channels
        raise ValueError("halo_term must be '1h', '2h', or 'combined'")


@dataclass(frozen=True)
class LOSVelocityMoments:
    """Dimensional moments of one signed LOS velocity component.

    ``c3`` and ``c4`` are ``None`` for a second-order-only halo provider.
    Standardized moments are returned only when those higher moments exist.
    """

    mean: FloatArray
    c2: FloatArray
    c3: FloatArray | None
    c4: FloatArray | None
    skewness: FloatArray | None = None
    excess_kurtosis: FloatArray | None = None

    @property
    def has_higher_order(self) -> bool:
        """Whether third- and fourth-order LOS moments are available."""
        return self.c3 is not None and self.c4 is not None


def project_los_moments(
    moments: PairwiseVelocityMoments,
    mu_los: ArrayLike,
    *,
    standardized: bool = False,
) -> LOSVelocityMoments:
    """Project radial/transverse central moments onto a line of sight.

    A scalar ``mu_los`` preserves the moment-array shape. A non-scalar input
    uses an explicit outer-product convention: the output shape is
    ``mu_los.shape + moments.c20.shape``. Mean and variance require only the
    baseline second-order fields. ``c3``, ``c4``, and standardized moments are
    ``None`` when the complete higher-order halo input was not supplied.
    """
    if not isinstance(moments, PairwiseVelocityMoments):
        raise TypeError("moments must be PairwiseVelocityMoments")
    mu = np.asarray(mu_los, dtype=float)
    if np.any(~np.isfinite(mu)):
        raise ValueError("mu_los must contain only finite values")
    maximum = float(np.max(np.abs(mu), initial=0.0))
    if maximum > 1.0 + 1e-12:
        raise ValueError("mu_los must lie in [-1, 1]")
    mu = np.clip(mu, -1.0, 1.0)
    moment_shape = np.asarray(moments.c20).shape
    if mu.ndim == 0:
        projected_mu = mu

        def expand(values: ArrayLike) -> FloatArray:
            return np.asarray(values, dtype=float)

    else:
        projected_mu = mu[(...,) + (None,) * len(moment_shape)]

        def expand(values: ArrayLike) -> FloatArray:
            array = np.asarray(values, dtype=float)
            return array.reshape((1,) * mu.ndim + moment_shape)

    mu_sq = projected_mu**2
    transverse_sq = 1.0 - mu_sq
    mean = projected_mu * expand(moments.m10)
    c2 = mu_sq * expand(moments.c20) + transverse_sq * expand(moments.c02)
    if not moments.has_higher_order:
        return LOSVelocityMoments(
            mean=np.asarray(mean),
            c2=np.asarray(c2),
            c3=None,
            c4=None,
        )
    c3 = (
        projected_mu**3 * expand(moments.c30)
        + 3.0
        * projected_mu
        * transverse_sq
        * expand(moments.c12)
    )
    c4 = (
        projected_mu**4 * expand(moments.c40)
        + 6.0
        * mu_sq
        * transverse_sq
        * expand(moments.c22)
        + transverse_sq**2 * expand(moments.c04)
    )
    skewness = None
    excess_kurtosis = None
    if standardized:
        positive = c2 > 0.0
        skewness = np.full_like(c2, np.nan, dtype=float)
        excess_kurtosis = np.full_like(c2, np.nan, dtype=float)
        denominator_3 = np.zeros_like(c2)
        denominator_4 = np.zeros_like(c2)
        np.power(c2, 1.5, out=denominator_3, where=positive)
        np.square(c2, out=denominator_4, where=positive)
        np.divide(c3, denominator_3, out=skewness, where=positive)
        np.divide(c4, denominator_4, out=excess_kurtosis, where=positive)
        excess_kurtosis[positive] -= 3.0
    return LOSVelocityMoments(
        mean=np.asarray(mean),
        c2=np.asarray(c2),
        c3=np.asarray(c3),
        c4=np.asarray(c4),
        skewness=skewness,
        excess_kurtosis=excess_kurtosis,
    )


def _negative_limit(values: FloatArray, tolerance: float) -> float:
    scale = max(1.0, float(np.max(np.abs(values), initial=0.0)))
    return -tolerance * scale


def validate_variance(name: str, values: ArrayLike, tolerance: float) -> FloatArray:
    """Validate a variance array without clipping tolerated roundoff values."""
    array = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    minimum = float(np.min(array, initial=0.0))
    if minimum < _negative_limit(array, tolerance):
        raise ValueError(f"{name} contains a materially negative variance ({minimum:.6g})")
    return array


def _validate_pair_factor_input(
    name: str,
    xi: ArrayLike,
    tolerance: float,
) -> FloatArray:
    """Validate every conditional ``1 + xi`` value without a cube copy."""
    array = np.asarray(xi, dtype=float)
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    minimum = 1.0 + float(np.min(array, initial=0.0))
    maximum = 1.0 + float(np.max(array, initial=0.0))
    scale = max(1.0, abs(minimum), abs(maximum))
    if minimum < -tolerance * scale:
        raise ValueError(
            f"{name} contains materially negative 1 + xi_hh ({minimum:.6g})"
        )
    return array


def moments_from_densities(
    D: ArrayLike,
    J10: ArrayLike,
    J20: ArrayLike,
    J02: ArrayLike,
    *,
    J30: ArrayLike | None = None,
    J12: ArrayLike | None = None,
    J40: ArrayLike | None = None,
    J22: ArrayLike | None = None,
    J04: ArrayLike | None = None,
    tolerance: float,
    allow_signed_density: bool = False,
    r: ArrayLike | None = None,
    pair_channel: str = "combined",
    halo_term: str = "combined",
    assumptions: Mapping[str, object] | None = None,
) -> PairwiseVelocityMoments:
    """Normalize raw moment densities and validate the resulting variances.

    ``allow_signed_density`` is reserved for an additive numerical component,
    such as a finite-window Hankel transform of a one-halo profile.  Its raw
    density is preserved so that summing components exactly reproduces the
    real-space clustering decomposition; normalized component moments are
    defined only where that component is positive.
    """
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")
    D_array = np.asarray(D, dtype=float)
    shape = D_array.shape
    arrays = {
        "D": D_array,
        "J10": _as_field("J10", J10, shape),
        "J20": _as_field("J20", J20, shape),
        "J02": _as_field("J02", J02, shape),
    }
    optional_densities = (J30, J12, J40, J22, J04)
    if any(value is not None for value in optional_densities) and not all(
        value is not None for value in optional_densities
    ):
        raise ValueError(
            "higher raw densities must provide all of J30, J12, J40, J22, J04"
        )
    has_higher_order = all(value is not None for value in optional_densities)
    if has_higher_order:
        for name, value in zip(
            ("J30", "J12", "J40", "J22", "J04"),
            optional_densities,
        ):
            arrays[name] = _as_field(name, value, shape)
    if np.any(~np.isfinite(D_array)):
        raise ValueError("D must contain only finite values")
    if not allow_signed_density:
        minimum = float(np.min(D_array, initial=0.0))
        density_scale = float(np.max(np.abs(D_array), initial=0.0))
        if minimum < -tolerance * density_scale:
            raise ValueError(f"pair density D is materially negative ({minimum:.6g})")
        # Negative values no larger than relative roundoff around an exact
        # zero are made exactly zero. Material values were rejected above;
        # report any correction so it cannot be mistaken for silent clipping.
        if np.any(D_array < 0.0):
            warnings.warn(
                "roundoff-level negative pair density was set to zero after "
                "passing numerical_tolerance",
                RuntimeWarning,
                stacklevel=2,
            )
            D_array = np.where(D_array < 0.0, 0.0, D_array)
            arrays["D"] = D_array

    valid = D_array > 0.0
    density_names = ("J10", "J20", "J02")
    moment_names = ("m10", "m20", "m02")
    if has_higher_order:
        density_names += ("J30", "J12", "J40", "J22", "J04")
        moment_names += _HIGHER_RAW_NAMES
    normalized: dict[str, FloatArray] = {}
    for density_name, moment_name in zip(density_names, moment_names):
        values = np.full(shape, np.nan, dtype=float)
        np.divide(arrays[density_name], D_array, out=values, where=valid)
        normalized[moment_name] = values
    central = raw_to_central_moments(**normalized)

    validate_variance("c20", central.c20[valid], tolerance)
    validate_variance("c02", central.c02[valid], tolerance)
    if has_higher_order:
        validate_variance("c40", central.c40[valid], tolerance)
        validate_variance("c22", central.c22[valid], tolerance)
        validate_variance("c04", central.c04[valid], tolerance)
    r_array = None
    if r is not None:
        r_array = _as_field("r", r, shape)
    return PairwiseVelocityMoments(
        D=D_array,
        J10=arrays["J10"],
        J20=arrays["J20"],
        J02=arrays["J02"],
        m10=normalized["m10"],
        m20=normalized["m20"],
        m02=normalized["m02"],
        c20=central.c20,
        c02=central.c02,
        valid=valid,
        **{
            name: arrays.get(name)
            for name in ("J30", "J12", "J40", "J22", "J04")
        },
        **{name: normalized.get(name) for name in _HIGHER_RAW_NAMES},
        **{name: getattr(central, name) for name in _HIGHER_CENTRAL_NAMES},
        r=r_array,
        pair_channel=str(pair_channel),
        halo_term=str(halo_term),
        assumptions={} if assumptions is None else dict(assumptions),
    )


def combine_moment_densities(
    *components: PairwiseVelocityMoments,
    tolerance: float,
    allow_signed_density: bool = False,
    pair_channel: str | None = None,
    halo_term: str | None = None,
) -> PairwiseVelocityMoments:
    """Add arbitrary components at raw-density level, then normalize once.

    All components must have identical one-dimensional shapes and either all
    provide the same exact ``r`` grid or all omit it.  ``allow_signed_density``
    is intended only for additive one-halo transform components whose finite
    Hankel window can ring below zero; actual-pair totals remain non-negative.
    """
    if not components:
        raise ValueError("at least one component is required")
    if any(
        not isinstance(component, PairwiseVelocityMoments)
        for component in components
    ):
        raise TypeError("all components must be PairwiseVelocityMoments")
    shape = np.asarray(components[0].D, dtype=float).shape
    if len(shape) != 1:
        raise ValueError("velocity-moment components must be one-dimensional")
    higher_flags = [component.has_higher_order for component in components]
    if any(higher_flags) and not all(higher_flags):
        raise ValueError(
            "cannot combine second-order and higher-order velocity results"
        )
    has_higher_order = all(higher_flags)
    density_names = ("D", "J10", "J20", "J02")
    if has_higher_order:
        density_names += ("J30", "J12", "J40", "J22", "J04")
    for index, component in enumerate(components):
        for name in density_names:
            values = np.asarray(getattr(component, name), dtype=float)
            if values.shape != shape:
                raise ValueError(
                    f"component {index} {name} has shape {values.shape}; "
                    f"expected {shape}"
                )
            if np.any(~np.isfinite(values)):
                raise ValueError(f"component {index} {name} must be finite")

    supplied_r = [
        component.r for component in components if component.r is not None
    ]
    if supplied_r and len(supplied_r) != len(components):
        raise ValueError("components must either all provide r or all omit it")
    for index, component_r in enumerate(supplied_r):
        _as_field(f"component {index} r", component_r, shape)
    r = supplied_r[0] if supplied_r else None
    if r is not None and any(
        not np.array_equal(component_r, r) for component_r in supplied_r[1:]
    ):
        raise ValueError("velocity-moment components use incompatible r grids")

    channel_names = {component.pair_channel for component in components}
    if pair_channel is None:
        if len(channel_names) == 1:
            pair_channel = next(iter(channel_names))
        else:
            order = ("cc", "cs", "sc", "ss")
            ordered = [name for name in order if name in channel_names]
            if len(ordered) == len(order):
                pair_channel = "all"
            elif ordered:
                pair_channel = "+".join(ordered)
            else:
                pair_channel = "combined"
    halo_terms = {component.halo_term for component in components}
    if halo_term is None:
        halo_term = next(iter(halo_terms)) if len(halo_terms) == 1 else "combined"

    assumptions: dict[str, object] = {}
    for component in components:
        assumptions.update(component.assumptions)
    assumptions["combined_components"] = tuple(
        (component.halo_term, component.pair_channel) for component in components
    )

    totals = {name: np.zeros(shape, dtype=float) for name in density_names}
    for component in components:
        for name in totals:
            totals[name] += getattr(component, name)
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
        allow_signed_density=allow_signed_density,
        r=r,
        pair_channel=pair_channel,
        halo_term=halo_term,
        assumptions=assumptions,
    )


def validate_evaluated_halo_moments(
    moments: HaloPairMoments,
    *,
    shape: tuple[int, int, int],
    tolerance: float,
    symmetry_tolerance: float | None = None,
) -> HaloPairMoments:
    """Validate fields returned by any halo-moment provider.

    If ``symmetry_tolerance`` is supplied, every conditional halo field must
    be symmetric under ``M1 <-> M2`` to that relative tolerance.  The check is
    evaluated in M1 slices to avoid another full ``(M1, M2, r)`` temporary.
    """
    if not isinstance(moments, HaloPairMoments):
        raise TypeError("halo moment provider must return HaloPairMoments")
    m10 = _as_field("m10_h", moments.m10, shape)
    c20 = validate_variance("c20_h", _as_field("c20_h", moments.c20, shape), tolerance)
    c02 = validate_variance("c02_h", _as_field("c02_h", moments.c02, shape), tolerance)
    fields: dict[str, FloatArray] = {"m10": m10, "c20": c20, "c02": c02}
    if moments.has_higher_order:
        for name in ("c30", "c12"):
            fields[name] = _as_field(f"{name}_h", getattr(moments, name), shape)
        for name in ("c40", "c22", "c04"):
            fields[name] = validate_variance(
                f"{name}_h",
                _as_field(f"{name}_h", getattr(moments, name), shape),
                tolerance,
            )
    if symmetry_tolerance is not None:
        symmetry_tolerance = float(symmetry_tolerance)
        if not np.isfinite(symmetry_tolerance) or symmetry_tolerance < 0.0:
            raise ValueError("symmetry_tolerance must be finite and non-negative")

        def check_symmetry(name: str, values: FloatArray) -> FloatArray:
            transposed = values.transpose(1, 0, 2)
            difference = 0.0
            scale = 1.0
            for start in range(0, values.shape[0], 8):
                mass1 = slice(start, min(start + 8, values.shape[0]))
                difference = max(
                    difference,
                    float(
                        np.max(
                            np.abs(values[mass1] - transposed[mass1]),
                            initial=0.0,
                        )
                    ),
                )
                scale = max(
                    scale,
                    float(np.max(np.abs(values[mass1]), initial=0.0)),
                )
            relative = difference / scale
            if relative > symmetry_tolerance:
                raise ValueError(
                    f"{name} is asymmetric under M1 <-> M2: "
                    f"max relative difference {relative:.3e} exceeds "
                    f"symmetry_tolerance={symmetry_tolerance:.3e}"
                )
            return values

        for name, values in tuple(fields.items()):
            fields[name] = check_symmetry(f"{name}_h", values)
    return HaloPairMoments(**fields)


def validate_evaluated_dispersions(
    dispersions: GalaxyVelocityDispersions,
    *,
    shape: tuple[int],
    tolerance: float,
) -> GalaxyVelocityDispersions:
    """Validate fields returned by any residual-dispersion provider."""
    if not isinstance(dispersions, GalaxyVelocityDispersions):
        raise TypeError(
            "velocity dispersion provider must return GalaxyVelocityDispersions"
        )
    sigma_c_sq = validate_variance(
        "sigma_c_sq",
        _as_field("sigma_c_sq", dispersions.sigma_c_sq, shape),
        tolerance,
    )
    sigma_s_sq = validate_variance(
        "sigma_s_sq",
        _as_field("sigma_s_sq", dispersions.sigma_s_sq, shape),
        tolerance,
    )
    return GalaxyVelocityDispersions(
        sigma_c_sq=sigma_c_sq,
        sigma_s_sq=sigma_s_sq,
    )


def _zero_moments(
    values: ArrayLike,
    tolerance: float,
    *,
    r: ArrayLike | None = None,
    pair_channel: str = "cc",
    halo_term: str = "1h",
    include_higher_order: bool = False,
) -> PairwiseVelocityMoments:
    zeros = np.zeros_like(np.asarray(values, dtype=float))
    return moments_from_densities(
        zeros,
        zeros.copy(),
        zeros.copy(),
        zeros.copy(),
        **(
            {
                "J30": zeros.copy(),
                "J12": zeros.copy(),
                "J40": zeros.copy(),
                "J22": zeros.copy(),
                "J04": zeros.copy(),
            }
            if include_higher_order
            else {}
        ),
        tolerance=tolerance,
        r=r,
        pair_channel=pair_channel,
        halo_term=halo_term,
    )


def one_halo_velocity_moments(
    *,
    pair_kernels: _OneHaloPairChannels,
    dispersions: GalaxyVelocityDispersions,
    tolerance: float,
    include_higher_order: bool = True,
) -> OrderedPairVelocityMoments:
    """Integrate one-halo moments through the shared real-space pair kernels.

    The supplied kernels already contain ``dn/dlog10M``, the HOD's actual
    ``NcNs`` or ``NsNs_minus_1`` factorial moment, and the existing satellite
    profile or satellite-profile self-convolution.  ``cs`` and ``sc`` are
    integrated as distinct ordered channels; their equal kernels reproduce
    the real-space auto-correlation factor of two only when both are summed.
    When ``include_higher_order`` is true, the Gaussian fourth moments
    integrate the mass-dependent pair variance squared inside each kernel.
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

    def channel(
        name: str,
        kernel: _OneHaloPairKernel,
        pair_variance: FloatArray,
    ) -> PairwiseVelocityMoments:
        variance_field = np.broadcast_to(
            pair_variance[:, None],
            kernel.mass_weight.shape,
        )
        integration_fields: dict[str, ArrayLike | None] = {
            "D": None,
            "J20": variance_field,
        }
        if include_higher_order:
            integration_fields["J22"] = variance_field**2
        densities = kernel.integrate_many(
            integration_fields,
            # The existing finite-window profile convolution can ring below
            # zero. Preserve that signed additive component for exact 2PCF
            # closure, and define normalized moments only where D > 0.
            validate_pair_density=False,
        )
        zeros = np.zeros_like(densities["D"])
        higher_densities = {}
        if include_higher_order:
            higher_densities = {
                "J30": zeros.copy(),
                "J12": zeros.copy(),
                "J40": 3.0 * densities["J22"],
                "J22": densities["J22"],
                "J04": 3.0 * densities["J22"],
            }
        return moments_from_densities(
            densities["D"],
            zeros,
            densities["J20"],
            densities["J20"].copy(),
            **higher_densities,
            tolerance=tolerance,
            allow_signed_density=True,
            r=kernel.r,
            pair_channel=name,
            halo_term="1h",
            assumptions={
                "residual_model": "independent_isotropic_gaussian",
                "halo_bulk_velocity": "cancels_within_host",
                "maximum_moment_order": 4 if include_higher_order else 2,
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


@dataclass(frozen=True)
class _HostCenterRawMomentField:
    """Lazily dress a halo moment on one M1 chunk."""

    kind: str
    halo_moments: HaloPairMoments
    sigma_1_sq: FloatArray
    sigma_2_sq: FloatArray

    def mass1_chunk(self, mass1: slice) -> FloatArray:
        m10 = self.halo_moments.m10[mass1]
        if self.kind == "m10":
            return m10
        residual = (
            self.sigma_1_sq[mass1, None, None]
            + self.sigma_2_sq[None, :, None]
        )
        if self.kind == "m20":
            return self.halo_moments.c20[mass1] + residual + m10**2
        if self.kind == "m02":
            return self.halo_moments.c02[mass1] + residual
        if not self.halo_moments.has_higher_order:
            raise ValueError(
                f"raw-moment field {self.kind!r} requires higher halo moments"
            )
        c20_g = self.halo_moments.c20[mass1] + residual
        c02_g = self.halo_moments.c02[mass1] + residual
        if self.kind == "m30":
            return self.halo_moments.c30[mass1] + 3.0 * m10 * c20_g + m10**3
        if self.kind == "m12":
            return self.halo_moments.c12[mass1] + m10 * c02_g
        residual_sq = residual**2
        c40_g = (
            self.halo_moments.c40[mass1]
            + 6.0 * residual * self.halo_moments.c20[mass1]
            + 3.0 * residual_sq
        )
        c22_g = (
            self.halo_moments.c22[mass1]
            + residual
            * (self.halo_moments.c20[mass1] + self.halo_moments.c02[mass1])
            + residual_sq
        )
        c04_g = (
            self.halo_moments.c04[mass1]
            + 6.0 * residual * self.halo_moments.c02[mass1]
            + 3.0 * residual_sq
        )
        if self.kind == "m40":
            return (
                c40_g
                + 4.0 * m10 * self.halo_moments.c30[mass1]
                + 6.0 * m10**2 * c20_g
                + m10**4
            )
        if self.kind == "m22":
            return (
                c22_g
                + 2.0 * m10 * self.halo_moments.c12[mass1]
                + m10**2 * c02_g
            )
        if self.kind == "m04":
            return c04_g
        raise ValueError(f"unknown raw-moment field {self.kind!r}")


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
) -> PairwiseVelocityMoments:
    fields = {
        "D": None,
        "J10": _HostCenterRawMomentField(
            "m10", halo_moments, sigma_1_sq, sigma_2_sq
        ),
        "J20": _HostCenterRawMomentField(
            "m20", halo_moments, sigma_1_sq, sigma_2_sq
        ),
        "J02": _HostCenterRawMomentField(
            "m02", halo_moments, sigma_1_sq, sigma_2_sq
        ),
    }
    if halo_moments.has_higher_order:
        fields.update(
            {
                density_name: _HostCenterRawMomentField(
                    raw_name,
                    halo_moments,
                    sigma_1_sq,
                    sigma_2_sq,
                )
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


def two_halo_velocity_moments(
    *,
    pair_kernels: _TwoHaloPairChannels,
    halo_moments: HaloPairMoments,
    dispersions: GalaxyVelocityDispersions,
    tolerance: float,
    profile_geometry: str = "host_center",
    chunk_size: int | None = None,
) -> OrderedPairVelocityMoments:
    """Integrate ordered two-halo moments in the host-centre approximation.

    Satellite profiles affect the shared mass-pair weights.  In this initial
    fast mode the conditional halo moments are evaluated at ``R = r`` with
    ``R_hat = r_hat``. The optional third-/fourth-order halo fields are dressed
    and mixed through raw moments. Finite-profile rotation is provided by the
    separate convolved second- and fourth-order reference modes.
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
        ),
        sc=_host_center_two_halo_channel(
            name="sc",
            kernel=pair_kernels.sc,
            halo_moments=halo_moments,
            sigma_1_sq=dispersions.sigma_s_sq,
            sigma_2_sq=dispersions.sigma_c_sq,
            tolerance=tolerance,
            chunk_size=chunk_size,
        ),
        ss=_host_center_two_halo_channel(
            name="ss",
            kernel=pair_kernels.ss,
            halo_moments=halo_moments,
            sigma_1_sq=dispersions.sigma_s_sq,
            sigma_2_sq=dispersions.sigma_s_sq,
            tolerance=tolerance,
            chunk_size=chunk_size,
        ),
    )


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
    if np.any(~np.isfinite(R)) or np.any(R < 0.0):
        raise ValueError(
            f"{context} interpolation radii must be finite and non-negative"
        )
    if (
        source_r.ndim != 1
        or source_r.size < 2
        or np.any(~np.isfinite(source_r))
        or np.any(source_r <= 0.0)
        or np.any(np.diff(source_r) <= 0.0)
    ):
        raise ValueError(
            f"{context} source_r must be a finite, positive, strictly "
            "increasing 1D grid"
        )
    if xi.shape != source_r.shape or np.any(~np.isfinite(xi)):
        raise ValueError(f"{context} xi must be finite and match source_r")
    source_fields: dict[str, FloatArray] = {}
    for name, values in fields.items():
        array = np.asarray(values, dtype=float)
        if array.shape != source_r.shape or np.any(~np.isfinite(array)):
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


def _conditional_galaxy_raw_moments(
    fields: Mapping[str, FloatArray],
    *,
    residual_variance: float,
) -> RawVelocityMoments:
    """Dress conditional halo moments with isotropic Gaussian pair noise."""
    residual = float(residual_variance)
    c20_g = fields["c20"] + residual
    c02_g = fields["c02"] + residual
    if "c30" not in fields:
        return central_to_raw_moments(
            m10=fields["m10"],
            c20=c20_g,
            c02=c02_g,
        )
    residual_sq = residual**2
    return central_to_raw_moments(
        m10=fields["m10"],
        c20=c20_g,
        c02=c02_g,
        c30=fields["c30"],
        c12=fields["c12"],
        c40=(
            fields["c40"]
            + 6.0 * residual * fields["c20"]
            + 3.0 * residual_sq
        ),
        c22=(
            fields["c22"]
            + residual * (fields["c20"] + fields["c02"])
            + residual_sq
        ),
        c04=(
            fields["c04"]
            + 6.0 * residual * fields["c02"]
            + 3.0 * residual_sq
        ),
    )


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
    if np.any(~np.isfinite(g)):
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
    angular = np.einsum("...u,u->...", values, mu_weights, optimize=True)
    angular *= radial_measure[None, :]
    return np.trapezoid(angular, active_y, axis=1)


def _integrate_finite_offset_pair(
    *,
    r: FloatArray,
    y: FloatArray,
    kernel_y: FloatArray,
    maximum_y: float,
    mu_y: FloatArray,
    mu_weights: FloatArray,
    source_r: FloatArray,
    xi: FloatArray,
    halo_moments: HaloPairMoments,
    residual_variance: float,
    tolerance: float,
    context: str,
    log_source_r: FloatArray | None = None,
) -> dict[str, FloatArray]:
    support = y <= maximum_y * (1.0 + 1e-12)
    if np.count_nonzero(support) < 2:
        raise ValueError(f"{context} offset kernel is unresolved on transform_r")
    active_y = y[support]
    active_kernel = kernel_y[support]
    R, gamma = _separation_geometry(
        r,
        active_y,
        mu_y,
        tolerance=tolerance,
    )
    pair_factor, conditional = _interpolate_conditional_fields(
        R=R,
        source_r=source_r,
        xi=xi,
        fields=_halo_moment_fields(halo_moments),
        tolerance=tolerance,
        context=context,
        log_source_r=log_source_r,
    )
    del R
    radial_measure = 2.0 * np.pi * active_y**2 * active_kernel

    def integrate(values: FloatArray) -> FloatArray:
        return _integrate_offset_field(
            values,
            mu_weights=mu_weights,
            radial_measure=radial_measure,
            active_y=active_y,
        )

    raw = _conditional_galaxy_raw_moments(
        conditional,
        residual_variance=residual_variance,
    )
    rotated = _rotate_axisymmetric_raw_moments(
        raw,
        gamma,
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
    raw = _conditional_galaxy_raw_moments(
        conditional,
        residual_variance=residual_variance,
    )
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
                        fields = _integrate_finite_offset_pair(
                            r=r_chunk,
                            y=offset_kernels.y,
                            kernel_y=kernel_y,
                            maximum_y=offset_kernels.maximum_offset(
                                name, mass1, mass2
                            ),
                            mu_y=mu_y,
                            mu_weights=mu_weights,
                            source_r=source_r_array,
                            xi=xi_array[mass1, mass2],
                            halo_moments=pair_halo_moments,
                            residual_variance=residual,
                            tolerance=tolerance,
                            context=context,
                            log_source_r=log_source_r,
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


def combine_one_two_halo_channels(
    one_halo: OrderedPairVelocityMoments,
    two_halo: OrderedPairVelocityMoments,
    *,
    tolerance: float,
) -> tuple[OrderedPairVelocityMoments, PairwiseVelocityMoments]:
    """Combine one/two-halo terms and then all four ordered channels."""
    channels = OrderedPairVelocityMoments(
        **{
            name: combine_moment_densities(
                getattr(one_halo, name),
                getattr(two_halo, name),
                tolerance=tolerance,
            )
            for name in ("cc", "cs", "sc", "ss")
        }
    )
    total = combine_moment_densities(
        channels.cc,
        channels.cs,
        channels.sc,
        channels.ss,
        tolerance=tolerance,
    )
    return channels, total
