"""Private mass-resolved galaxy pair kernels shared by halo-model observables.

The explicit mass integration coordinate is ``logM = log10(M / (M_sun/h))``.
Mass-resolved weights therefore exclude ``dlogM`` itself.  One-halo weights
have layout ``(M, r)`` and ordered two-halo chunks have layout
``(M1_chunk, M2, r)``.

Two-halo *actual-pair* weights contain ``1 + xi``.  The correlation-excess
integrals retained for the existing real-space 2PCF are deliberately exposed
through separately named ``integrated_excess_*`` methods.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .ft import interp_along_last_logx, pk2xi_along_axis
from .kernels import (
    _integrate_one_halo_mass_weight,
    _one_halo_cs_mass_weight,
    _one_halo_ss_mass_weight,
    _safe_inv,
    _two_halo_occupation_weights,
    double_mass_integral,
)


FloatArray = NDArray[np.float64]
OneHaloField = ArrayLike | Callable[[FloatArray, FloatArray], ArrayLike]


class _Mass1ChunkField(Protocol):
    """Internal field evaluated directly on an M1 slice."""

    def mass1_chunk(self, mass1: slice) -> ArrayLike: ...


TwoHaloField = (
    ArrayLike
    | Callable[[FloatArray, FloatArray, FloatArray], ArrayLike]
    | _Mass1ChunkField
)


def _as_grid(
    name: str,
    values: ArrayLike,
    *,
    positive: bool = False,
    minimum_size: int = 2,
) -> FloatArray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size < minimum_size:
        raise ValueError(
            f"{name} must be a 1D array with at least {minimum_size} entries"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if positive and np.any(array <= 0.0):
        raise ValueError(f"{name} must be strictly positive")
    if np.any(np.diff(array) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing")
    return array


def _as_array(name: str, values: ArrayLike, shape: tuple[int, ...]) -> FloatArray:
    array = np.asarray(values, dtype=float)
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}; expected {shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _as_nonnegative_mass_field(
    name: str, values: ArrayLike, shape: tuple[int, ...]
) -> FloatArray:
    array = _as_array(name, values, shape)
    if np.any(array < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return array


def _validate_pair_density(
    name: str, values: FloatArray, tolerance: float
) -> None:
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")
    scale = max(1.0, float(np.max(np.abs(values), initial=0.0)))
    minimum = float(np.min(values, initial=0.0))
    if minimum < -tolerance * scale:
        raise ValueError(
            f"{name} is negative beyond numerical tolerance "
            f"(minimum {minimum:.6g})"
        )


def _evaluate_one_halo_field(
    field: OneHaloField | None,
    *,
    logM: FloatArray,
    r: FloatArray,
) -> FloatArray | None:
    if field is None:
        return None
    expected = (logM.size, r.size)
    if callable(field):
        values = field(r[None, :], logM[:, None])
    else:
        values = field
    return _as_array("one-halo integration field", values, expected)


def _evaluate_two_halo_field_chunk(
    field: TwoHaloField | None,
    *,
    mass1: slice,
    logM: FloatArray,
    r: FloatArray,
) -> FloatArray | None:
    if field is None:
        return None
    n_chunk = mass1.stop - mass1.start
    expected = (n_chunk, logM.size, r.size)
    if hasattr(field, "mass1_chunk"):
        values = field.mass1_chunk(mass1)
    elif callable(field):
        values = field(
            r[None, None, :],
            logM[mass1, None, None],
            logM[None, :, None],
        )
    else:
        array = np.asarray(field, dtype=float)
        full_shape = (logM.size, logM.size, r.size)
        if array.shape != full_shape:
            raise ValueError(
                "two-halo integration field has shape "
                f"{array.shape}; expected {full_shape}"
            )
        values = array[mass1]
    return _as_array("two-halo integration field chunk", values, expected)


@dataclass(frozen=True)
class _ArrayExcessCorrelation:
    """Mass-pair correlation excess already tabulated on the output r grid."""

    r: FloatArray
    values: FloatArray

    def __post_init__(self) -> None:
        r = _as_grid("r", self.r, positive=True, minimum_size=1)
        values = np.asarray(self.values, dtype=float)
        if values.ndim != 3 or values.shape[0] != values.shape[1]:
            raise ValueError("excess correlation must have shape (N_M, N_M, N_r)")
        values = _as_array(
            "excess correlation", values, (values.shape[0], values.shape[0], r.size)
        )
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "values", values)

    @property
    def n_mass(self) -> int:
        return self.values.shape[0]

    def mass1_chunk(self, mass1: slice) -> FloatArray:
        return self.values[mass1]


@dataclass(frozen=True)
class _ProfiledFourierExcessCorrelation:
    """Lazily transform a profiled halo-excess field for an M1 chunk.

    The transform depends only on ``P_hh`` and the satellite profiles, both
    fixed for the lifetime of a ``HaloModel``, so an owner-supplied ``cache``
    lets the result survive across HOD evaluations instead of being rebuilt on
    every call to ``galaxy_clustering`` or ``galaxy_velocity_moments``.
    """

    r: FloatArray
    transform_r: FloatArray
    transform_k: FloatArray
    P_hh: FloatArray
    profile_1: FloatArray | None = None
    profile_2: FloatArray | None = None
    cache: dict[tuple[str, int, int], FloatArray] | None = None
    cache_key: str = ""

    def __post_init__(self) -> None:
        r = _as_grid("r", self.r, positive=True, minimum_size=1)
        transform_r = _as_grid("transform_r", self.transform_r, positive=True)
        transform_k = _as_grid("transform_k", self.transform_k, positive=True)
        P_hh = np.asarray(self.P_hh, dtype=float)
        if P_hh.ndim != 3 or P_hh.shape[0] != P_hh.shape[1]:
            raise ValueError("P_hh must have shape (N_M, N_M, N_k)")
        n_mass = P_hh.shape[0]
        P_hh = _as_array("P_hh", P_hh, (n_mass, n_mass, transform_k.size))
        if transform_r.size != transform_k.size:
            raise ValueError("transform_r and transform_k must have matching sizes")
        if r[0] < transform_r[0] or r[-1] > transform_r[-1]:
            raise ValueError("r must lie within transform_r; extrapolation is disabled")
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "transform_r", transform_r)
        object.__setattr__(self, "transform_k", transform_k)
        object.__setattr__(self, "P_hh", P_hh)
        for name in ("profile_1", "profile_2"):
            profile = getattr(self, name)
            if profile is not None:
                object.__setattr__(
                    self,
                    name,
                    _as_array(name, profile, (n_mass, transform_k.size)),
                )

    @property
    def n_mass(self) -> int:
        return self.P_hh.shape[0]

    def mass1_chunk(self, mass1: slice) -> FloatArray:
        key = (self.cache_key, mass1.start, mass1.stop)
        if self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                return cached
        power = self.P_hh[mass1]
        if self.profile_1 is not None:
            power = power * self.profile_1[mass1, None, :]
        if self.profile_2 is not None:
            power = power * self.profile_2[None, :, :]
        paired_r, xi = pk2xi_along_axis(self.transform_k, power, axis=-1)
        if not np.allclose(paired_r, self.transform_r):
            raise ValueError("profiled pair kernel returned an inconsistent r grid")
        if not np.array_equal(self.r, self.transform_r):
            xi = interp_along_last_logx(self.transform_r, xi, self.r)
        if self.cache is not None:
            self.cache[key] = xi
        return xi


ExcessCorrelation = _ArrayExcessCorrelation | _ProfiledFourierExcessCorrelation


@dataclass(frozen=True)
class _OneHaloPairKernel:
    """Mass-resolved actual-pair weight for one ordered one-halo channel."""

    channel: str
    logM: FloatArray
    r: FloatArray
    mass_weight: FloatArray
    pair_density_tolerance: float = 1e-12

    def __post_init__(self) -> None:
        if self.channel not in {"cs", "sc", "ss"}:
            raise ValueError("one-halo channel must be 'cs', 'sc', or 'ss'")
        logM = _as_grid("logM", self.logM)
        r = _as_grid("r", self.r, positive=True, minimum_size=1)
        tolerance = float(self.pair_density_tolerance)
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("pair_density_tolerance must be finite and non-negative")
        mass_weight = _as_array(
            f"{self.channel} one-halo mass weight",
            self.mass_weight,
            (logM.size, r.size),
        )
        object.__setattr__(self, "logM", logM)
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "mass_weight", mass_weight)
        object.__setattr__(self, "pair_density_tolerance", tolerance)

    def integrate(
        self,
        field: OneHaloField | None = None,
        *,
        validate_pair_density: bool = True,
    ) -> FloatArray:
        """Integrate ``W(M,r) * field(M,r)`` over ``dlog10M``."""
        return self.integrate_many(
            {"value": field},
            validate_pair_density=validate_pair_density,
        )["value"]

    def integrate_many(
        self,
        fields: Mapping[str, OneHaloField | None],
        *,
        validate_pair_density: bool = True,
    ) -> dict[str, FloatArray]:
        """Integrate several fields through this exact one-halo mass kernel."""
        if not fields:
            raise ValueError("at least one one-halo integration field is required")
        results: dict[str, FloatArray] = {}
        for name, field in fields.items():
            evaluated = _evaluate_one_halo_field(
                field,
                logM=self.logM,
                r=self.r,
            )
            integrand = (
                self.mass_weight
                if evaluated is None
                else self.mass_weight * evaluated
            )
            if not np.all(np.isfinite(integrand)):
                raise ValueError("one-halo weighted integrand must be finite")
            result = _integrate_one_halo_mass_weight(self.logM, integrand)
            if field is None and validate_pair_density:
                _validate_pair_density(
                    f"{self.channel} one-halo pair density",
                    result,
                    self.pair_density_tolerance,
                )
            results[name] = result
        return results

    def normalized_excess(self, n_1: float, n_2: float) -> FloatArray:
        """Return the legacy normalized 1-halo correlation contribution."""
        pair_density = self.integrate(validate_pair_density=False)
        return pair_density * (_safe_inv(n_1) * _safe_inv(n_2))


@dataclass(frozen=True)
class _TwoHaloPairKernel:
    """Lazy actual-pair and correlation-excess kernel for an ordered channel."""

    channel: str
    logM: FloatArray
    r: FloatArray
    weight_1: FloatArray
    weight_2: FloatArray
    excess: ExcessCorrelation
    transform_k: FloatArray | None = None
    P_hh: FloatArray | None = None
    profile_1: FloatArray | None = None
    profile_2: FloatArray | None = None
    pair_density_tolerance: float = 1e-12
    default_chunk_size: int = 8

    def __post_init__(self) -> None:
        if self.channel not in {"cc", "cs", "sc", "ss"}:
            raise ValueError("two-halo channel must be one of cc, cs, sc, ss")
        logM = _as_grid("logM", self.logM)
        r = _as_grid("r", self.r, positive=True, minimum_size=1)
        n_mass = logM.size
        weight_1 = _as_nonnegative_mass_field("weight_1", self.weight_1, (n_mass,))
        weight_2 = _as_nonnegative_mass_field("weight_2", self.weight_2, (n_mass,))
        if self.excess.n_mass != n_mass or not np.array_equal(self.excess.r, r):
            raise ValueError("excess correlation grids are incompatible with the pair kernel")
        tolerance = float(self.pair_density_tolerance)
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("pair_density_tolerance must be finite and non-negative")
        chunk_size = int(self.default_chunk_size)
        if chunk_size <= 0:
            raise ValueError("default_chunk_size must be positive")

        transform_k = self.transform_k
        P_hh = self.P_hh
        if (transform_k is None) != (P_hh is None):
            raise ValueError("transform_k and P_hh must be provided together")
        if transform_k is not None:
            transform_k = _as_grid("transform_k", transform_k, positive=True)
            P_hh = _as_array(
                "P_hh", P_hh, (n_mass, n_mass, transform_k.size)
            )
            for name in ("profile_1", "profile_2"):
                profile = getattr(self, name)
                if profile is not None:
                    object.__setattr__(
                        self,
                        name,
                        _as_array(name, profile, (n_mass, transform_k.size)),
                    )
        elif self.profile_1 is not None or self.profile_2 is not None:
            raise ValueError("Fourier profiles require transform_k and P_hh")

        object.__setattr__(self, "logM", logM)
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "weight_1", weight_1)
        object.__setattr__(self, "weight_2", weight_2)
        object.__setattr__(self, "transform_k", transform_k)
        object.__setattr__(self, "P_hh", P_hh)
        object.__setattr__(self, "pair_density_tolerance", tolerance)
        object.__setattr__(self, "default_chunk_size", chunk_size)

    def iter_actual_weight_chunks(
        self, *, chunk_size: int | None = None
    ) -> Iterator[tuple[slice, FloatArray]]:
        """Yield ``W_XY`` chunks with shape ``(M1_chunk, M2, r)``.

        The yielded weight contains HMF, mean occupations, profile/exclusion
        treatment, and the actual-pair factor ``1 + xi``.  It excludes only the
        explicit ``dlog10M1 dlog10M2`` integration measure.
        """
        size = self.default_chunk_size if chunk_size is None else int(chunk_size)
        if size <= 0:
            raise ValueError("chunk_size must be positive")
        for start in range(0, self.logM.size, size):
            mass1 = slice(start, min(start + size, self.logM.size))
            xi = self.excess.mass1_chunk(mass1)
            expected = (mass1.stop - mass1.start, self.logM.size, self.r.size)
            xi = _as_array(f"{self.channel} excess correlation chunk", xi, expected)
            pair_factor = 1.0 + xi
            _validate_pair_density(
                f"1 + xi_hh_{self.channel}",
                pair_factor,
                self.pair_density_tolerance,
            )
            # Roundoff-level negatives around exact exclusion are made zero
            # only after the explicit tolerance check above.  Report the
            # adjustment: exclusion roundoff must never be corrected silently.
            negative = pair_factor < 0.0
            if np.any(negative):
                warnings.warn(
                    "roundoff-level negative 1 + xi_hh was set to zero after "
                    "passing pair_density_tolerance",
                    RuntimeWarning,
                    stacklevel=2,
                )
                pair_factor[negative] = 0.0
            # ``pair_factor`` is already a new array from ``1 + xi``. Reuse
            # it for the final weight to avoid two additional chunk-sized
            # temporaries without mutating the user's correlation table.
            weight = pair_factor
            weight *= self.weight_1[mass1, None, None]
            weight *= self.weight_2[None, :, None]
            if not np.all(np.isfinite(weight)):
                raise ValueError(f"{self.channel} actual-pair weight must be finite")
            yield mass1, weight

    def integrate_actual(
        self,
        field: TwoHaloField | None = None,
        *,
        chunk_size: int | None = None,
    ) -> FloatArray:
        """Integrate ``W(M1,M2,r) * field`` over both mass coordinates."""
        return self.integrate_actual_many(
            {"value": field}, chunk_size=chunk_size
        )["value"]

    def integrate_actual_many(
        self,
        fields: Mapping[str, TwoHaloField | None],
        *,
        chunk_size: int | None = None,
    ) -> dict[str, FloatArray]:
        """Integrate several fields while evaluating each pair-weight chunk once."""
        if not fields:
            raise ValueError("at least one two-halo integration field is required")
        inner = {
            name: np.empty((self.logM.size, self.r.size), dtype=float)
            for name in fields
        }
        for mass1, weight in self.iter_actual_weight_chunks(chunk_size=chunk_size):
            for name, field in fields.items():
                evaluated = _evaluate_two_halo_field_chunk(
                    field, mass1=mass1, logM=self.logM, r=self.r
                )
                integrand = weight if evaluated is None else weight * evaluated
                if not np.all(np.isfinite(integrand)):
                    raise ValueError("two-halo weighted integrand must be finite")
                inner[name][mass1] = np.trapezoid(
                    integrand, self.logM, axis=1
                )
        result = {
            name: np.trapezoid(values, self.logM, axis=0)
            for name, values in inner.items()
        }
        for name, field in fields.items():
            if field is None:
                _validate_pair_density(
                    f"{self.channel} two-halo pair density",
                    result[name],
                    self.pair_density_tolerance,
                )
        return result

    def integrated_excess_correlation(self) -> FloatArray:
        """Integrate the legacy correlation excess, without the unity term."""
        if isinstance(self.excess, _ArrayExcessCorrelation):
            return double_mass_integral(
                self.logM,
                self.weight_1,
                self.weight_2,
                self.excess.values,
            )
        power = self.integrated_excess_power()
        paired_r, xi = pk2xi_along_axis(self.transform_k, power)
        if not np.allclose(paired_r, self.excess.transform_r):
            raise ValueError("integrated pair kernel returned an inconsistent r grid")
        if np.array_equal(self.r, self.excess.transform_r):
            return xi
        return interp_along_last_logx(self.excess.transform_r, xi, self.r)

    def integrated_excess_power(self) -> FloatArray:
        """Integrate the profiled correlation excess in Fourier space."""
        if self.transform_k is None or self.P_hh is None:
            raise ValueError(f"{self.channel} pair kernel has no Fourier representation")
        weight_1: FloatArray = self.weight_1
        weight_2: FloatArray = self.weight_2
        if self.profile_1 is not None:
            weight_1 = weight_1[:, None] * self.profile_1
        if self.profile_2 is not None:
            weight_2 = weight_2[:, None] * self.profile_2
        return double_mass_integral(
            self.logM, weight_1, weight_2, self.P_hh
        )

    def normalized_excess_correlation(
        self, n_1: float, n_2: float
    ) -> FloatArray:
        """Return the legacy normalized two-halo correlation excess."""
        integral = self.integrated_excess_correlation()
        return integral * (_safe_inv(n_1) * _safe_inv(n_2))

    def normalized_auto_excess_correlation(self, number_density: float) -> FloatArray:
        """Return a legacy auto-correlation with its original operation order."""
        integral = self.integrated_excess_correlation()
        inverse = _safe_inv(number_density)
        return integral * inverse * inverse

    def normalized_excess_power(self, n_1: float, n_2: float) -> FloatArray:
        """Return the legacy normalized profiled excess power."""
        integral = self.integrated_excess_power()
        return integral * (_safe_inv(n_1) * _safe_inv(n_2))

    def normalized_auto_excess_power(self, number_density: float) -> FloatArray:
        """Return a legacy auto-power with its original operation order."""
        integral = self.integrated_excess_power()
        inverse = _safe_inv(number_density)
        return integral * inverse * inverse


@dataclass(frozen=True)
class _OneHaloPairChannels:
    cs: _OneHaloPairKernel
    sc: _OneHaloPairKernel
    ss: _OneHaloPairKernel


@dataclass(frozen=True)
class _TwoHaloPairChannels:
    cc: _TwoHaloPairKernel
    cs: _TwoHaloPairKernel
    sc: _TwoHaloPairKernel
    ss: _TwoHaloPairKernel


@dataclass(frozen=True)
class _GalaxyPairKernels:
    """Mass-resolved one-/two-halo kernels for all supported ordered channels."""

    one_halo: _OneHaloPairChannels
    two_halo: _TwoHaloPairChannels


def _build_galaxy_pair_kernels(
    *,
    logM: ArrayLike,
    r: ArrayLike,
    dn_dlogM: ArrayLike,
    N_c: ArrayLike,
    N_s: ArrayLike,
    NcNs: ArrayLike,
    NsNs_minus_1: ArrayLike,
    u_s_r: ArrayLike,
    lambda_ss_r: ArrayLike,
    xi_hh: ArrayLike,
    two_halo_profile: str,
    transform_r: ArrayLike,
    transform_k: ArrayLike,
    P_hh_transform_k: ArrayLike,
    transform_u_s_k: ArrayLike,
    pair_density_tolerance: float = 1e-12,
    default_chunk_size: int = 8,
    profiled_excess_cache: dict[tuple[str, int, int], FloatArray] | None = None,
) -> _GalaxyPairKernels:
    """Build validated mass-resolved pair kernels from ``HaloModel`` arrays."""
    logM_array = _as_grid("logM", logM)
    r_array = _as_grid("r", r, positive=True, minimum_size=1)
    n_mass = logM_array.size
    dn = _as_nonnegative_mass_field("dn_dlogM", dn_dlogM, (n_mass,))
    occupations = {
        name: _as_nonnegative_mass_field(name, value, (n_mass,))
        for name, value in (
            ("N_c", N_c),
            ("N_s", N_s),
            ("NcNs", NcNs),
            ("NsNs_minus_1", NsNs_minus_1),
        )
    }
    u_s_r_array = _as_array("u_s_r", u_s_r, (n_mass, r_array.size))
    lambda_ss_array = _as_array(
        "lambda_ss_r", lambda_ss_r, (n_mass, r_array.size)
    )
    xi_array = _as_array(
        "xi_hh", xi_hh, (n_mass, n_mass, r_array.size)
    )

    cs_weight = _one_halo_cs_mass_weight(
        dn, occupations["NcNs"], u_s_r_array
    )
    ss_weight = _one_halo_ss_mass_weight(
        dn, occupations["NsNs_minus_1"], lambda_ss_array
    )
    one_cs = _OneHaloPairKernel(
        "cs", logM_array, r_array, cs_weight, pair_density_tolerance
    )
    one_sc = _OneHaloPairKernel(
        "sc", logM_array, r_array, cs_weight, pair_density_tolerance
    )
    one_ss = _OneHaloPairKernel(
        "ss", logM_array, r_array, ss_weight, pair_density_tolerance
    )

    w_c_1, w_c_2 = _two_halo_occupation_weights(
        dn, occupations["N_c"], occupations["N_c"]
    )
    w_cs_1, w_cs_2 = _two_halo_occupation_weights(
        dn, occupations["N_c"], occupations["N_s"]
    )
    w_sc_1, w_sc_2 = _two_halo_occupation_weights(
        dn, occupations["N_s"], occupations["N_c"]
    )
    w_s_1, w_s_2 = _two_halo_occupation_weights(
        dn, occupations["N_s"], occupations["N_s"]
    )

    array_excess = _ArrayExcessCorrelation(r_array, xi_array)
    common = dict(
        logM=logM_array,
        r=r_array,
        pair_density_tolerance=pair_density_tolerance,
        default_chunk_size=default_chunk_size,
    )
    two_cc = _TwoHaloPairKernel(
        "cc", weight_1=w_c_1, weight_2=w_c_2, excess=array_excess, **common
    )

    if two_halo_profile == "point":
        two_cs = _TwoHaloPairKernel(
            "cs", weight_1=w_cs_1, weight_2=w_cs_2, excess=array_excess, **common
        )
        two_sc = _TwoHaloPairKernel(
            "sc", weight_1=w_sc_1, weight_2=w_sc_2, excess=array_excess, **common
        )
        two_ss = _TwoHaloPairKernel(
            "ss", weight_1=w_s_1, weight_2=w_s_2, excess=array_excess, **common
        )
    elif two_halo_profile == "fourier":
        transform_r_array = _as_grid("transform_r", transform_r, positive=True)
        transform_k_array = _as_grid("transform_k", transform_k, positive=True)
        P_hh = _as_array(
            "P_hh_transform_k",
            P_hh_transform_k,
            (n_mass, n_mass, transform_k_array.size),
        )
        u_s_k = _as_array(
            "transform_u_s_k",
            transform_u_s_k,
            (n_mass, transform_k_array.size),
        )

        def profiled_excess(
            channel: str,
            profile_1: FloatArray | None,
            profile_2: FloatArray | None,
        ) -> _ProfiledFourierExcessCorrelation:
            return _ProfiledFourierExcessCorrelation(
                r=r_array,
                transform_r=transform_r_array,
                transform_k=transform_k_array,
                P_hh=P_hh,
                profile_1=profile_1,
                profile_2=profile_2,
                cache=profiled_excess_cache,
                cache_key=channel,
            )

        fourier_common = dict(transform_k=transform_k_array, P_hh=P_hh)
        two_cs = _TwoHaloPairKernel(
            "cs",
            weight_1=w_cs_1,
            weight_2=w_cs_2,
            excess=profiled_excess("cs", None, u_s_k),
            profile_2=u_s_k,
            **fourier_common,
            **common,
        )
        two_sc = _TwoHaloPairKernel(
            "sc",
            weight_1=w_sc_1,
            weight_2=w_sc_2,
            excess=profiled_excess("sc", u_s_k, None),
            profile_1=u_s_k,
            **fourier_common,
            **common,
        )
        two_ss = _TwoHaloPairKernel(
            "ss",
            weight_1=w_s_1,
            weight_2=w_s_2,
            excess=profiled_excess("ss", u_s_k, u_s_k),
            profile_1=u_s_k,
            profile_2=u_s_k,
            **fourier_common,
            **common,
        )
    else:
        raise ValueError("two_halo_profile must be 'point' or 'fourier'")

    return _GalaxyPairKernels(
        one_halo=_OneHaloPairChannels(cs=one_cs, sc=one_sc, ss=one_ss),
        two_halo=_TwoHaloPairChannels(
            cc=two_cc, cs=two_cs, sc=two_sc, ss=two_ss
        ),
    )
