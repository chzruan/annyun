"""Input contracts for conditional halo moments and galaxy dispersions.

The typed surface a caller supplies: halo-pair moment providers (tabulated or
callable), residual-dispersion providers, and the validators that every
integrator runs before touching the arrays. Tabulated adapters deliberately do
not interpolate or extrapolate.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._algebra import (
    _as_1d_grid,
    _as_field,
    _require_same_grid,
    validate_variance,
)


FloatArray = NDArray[np.float64]
_HIGHER_CENTRAL_NAMES = ("c30", "c12", "c40", "c22", "c04")
_HIGHER_RAW_NAMES = ("m30", "m12", "m40", "m22", "m04")
HaloMomentFunction = Callable[[FloatArray, FloatArray, FloatArray], ArrayLike]
MassVarianceFunction = Callable[[FloatArray], ArrayLike]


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


@dataclass(frozen=True)
class _ValidatedHaloPairMoments(HaloPairMoments):
    """Halo tables that have already passed ``validate_evaluated_halo_moments``.

    ``HaloModel`` validates once and the integrators validate again, which
    re-scans eight ``(M1, M2, r)`` cubes on every evaluation. This marker lets
    the second pass short-circuit while leaving direct callers of the
    integrators fully checked.
    """


def require_provider_signature(provider, name: str, parameters: tuple[str, ...]) -> None:
    """Check that ``provider.evaluate`` can actually be called as we call it.

    ``runtime_checkable`` Protocols only test that an attribute of the right
    name exists, so a provider whose ``evaluate`` takes the wrong keywords
    passes ``isinstance`` and then fails several frames deeper with an
    unrelated message. Binding the signature here -- without calling it, so a
    genuine ``TypeError`` from inside a correct provider is not swallowed --
    turns that into an error that names the offender.
    """
    evaluate = getattr(provider, "evaluate", None)
    if not callable(evaluate):
        raise TypeError(f"{name} must implement evaluate(...)")
    try:
        inspect.signature(evaluate).bind(**{parameter: None for parameter in parameters})
    except TypeError as error:
        raise TypeError(
            f"{name}: {type(provider).__name__}.evaluate cannot be called with "
            f"{list(parameters)} ({error}). A runtime_checkable Protocol only "
            "checks that the method exists, so the wrong signature gets this "
            "far."
        ) from error
    except (ValueError, AttributeError):
        # Builtins and some C extensions expose no introspectable signature;
        # accept them rather than rejecting a provider that may be fine.
        return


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
class SampledHaloVelocityDispersions:
    """One draw per halo: its own dispersion and the residual dispersions of its galaxies.

    All three are one-dimensional (per Cartesian component) and have one entry
    per halo. ``sigma_c`` and ``sigma_s`` are the standard deviations of the
    Gaussian residual velocities of that halo's central and satellites about
    its bulk velocity.
    """

    sigma_h: FloatArray
    sigma_c: FloatArray
    sigma_s: FloatArray


@dataclass(frozen=True)
class HaloDispersionVelocityBias:
    """Velocity bias on a halo dispersion that is drawn once per halo.

    Each halo gets one internal velocity dispersion ``sigma_h``, shared by its
    central and its satellites, drawn from a lognormal distribution about a
    median that depends on halo mass::

        ln sigma_h ~ Normal(ln sigma_median(logM), scatter(logM)**2)
        v_central   = v_halo + alpha_c * sigma_h * g
        v_satellite = v_halo + alpha_s * sigma_h * g'

    with ``g``, ``g'`` independent unit Gaussians per Cartesian component.
    The median and the scatter are never calculated internally: they are
    supplied by the caller, for example from an emulator of the simulations'
    halo dispersions.

    Parameters
    ----------
    sigma_median : callable
        ``sigma_median(logM)``: the median one-dimensional halo dispersion in
        the velocity unit of the catalogue, for an increasing array of
        ``log10(M / (M_sun/h))``. Must be positive and finite.
    scatter : float or callable
        Standard deviation of ``ln sigma_h`` at fixed mass; a number or
        ``scatter(logM)``. Zero gives every halo of a mass its median.
    alpha_c, alpha_s : float or callable
        Central and satellite velocity bias, numbers or functions of ``logM``.
        The defaults, 0.14 and 0.9, lie in the range that hydrodynamical
        simulations give for samples like luminous red galaxies; they are
        free parameters of the scheme.
    radial_shape : None or "jeans"
        ``None`` (default): a satellite's dispersion does not depend on its
        place in the halo. ``"jeans"``: it is ``alpha_s * sigma_h`` times the
        Jeans shape ``S(r / R)`` of the halo (:mod:`annyun.jeans`: isotropic
        orbits, unit mean square over the halo's satellites), so the
        dispersion averaged over a halo's satellites is unchanged.

    Used by :func:`annyun.populate.populate_hod` through :meth:`sample`.

    Notes
    -----
    ``sigma_median`` and ``scatter`` are called for every halo handed to
    :func:`~annyun.populate.populate_hod`, also for haloes that end up with no
    galaxy: they must be defined over the whole mass range of the catalogue.
    One normal deviate is drawn per halo, with zero scatter too, so the
    sequence of random numbers does not depend on the scatter.

    For a model of pairwise velocities :meth:`evaluate` gives only the
    residual variances averaged over the haloes of a mass (and over a halo's
    satellites). That is enough for the two-halo second moments, and for the
    one-halo second moments without a radial shape. It is not enough for:

    - fourth moments: with a scatter, the haloes of one mass have different
      dispersions and ``<sigma_h**4>`` exceeds ``<sigma_h**2>**2`` by
      :meth:`fourth_moment_ratio`, which a model must apply itself;
    - the radial shape: one-halo pairs at a given separation select satellites
      at particular radii, so their dispersion is not the halo average, and a
      satellite's own fourth moment exceeds that of a Gaussian of the mean
      variance by ``<S**4>``.

    annyun's own halo models (:class:`annyun.halo_model.HaloModel` and
    :class:`annyun.binned.BinnedHaloModel`) take the radial shape from this
    attribute and add what :meth:`evaluate` cannot give
    (:mod:`annyun.radial_shape`): the variance of one-halo pairs as a function
    of their separation, in the second and fourth moments, and the factor
    ``<S**4>`` in the fourth moments of pairs in two haloes. They need an
    :class:`~annyun.profiles.NFWProfile` for it. They still do not apply
    :meth:`fourth_moment_ratio`: with a scatter their fourth moments lack it,
    with or without a shape.

    With satellites of their own concentration (``eta`` in
    :meth:`satellite_shape`) the shape is still normalised to unit mean square
    over the satellites. The Jeans equation alone would make less concentrated
    satellites hotter on average; here that is left to ``alpha_s``, which keeps
    its meaning as the satellites' rms velocity in units of ``sigma_h``.
    """

    sigma_median: MassVarianceFunction
    scatter: float | MassVarianceFunction = 0.0
    alpha_c: float | MassVarianceFunction = 0.14
    alpha_s: float | MassVarianceFunction = 0.9
    radial_shape: str | None = None

    def __post_init__(self) -> None:
        if not callable(self.sigma_median):
            raise TypeError("sigma_median must be a function of logM")
        if self.radial_shape not in (None, "jeans"):
            raise ValueError('radial_shape must be None or "jeans"')
        for name in ("scatter", "alpha_c", "alpha_s"):
            value = getattr(self, name)
            if callable(value):
                continue
            value = float(value)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)

    def _on_masses(self, logM: ArrayLike) -> tuple[FloatArray, ...]:
        """Median, scatter and the two biases for every entry of ``logM``.

        The functions are called once, on the sorted distinct masses.
        """
        masses = np.asarray(logM, dtype=float)
        if masses.ndim != 1 or masses.size == 0:
            raise ValueError("logM must be a non-empty 1D array")
        if not np.all(np.isfinite(masses)):
            raise ValueError("logM must contain only finite values")
        unique, inverse = np.unique(masses, return_inverse=True)
        shape = unique.shape

        def field(name: str) -> FloatArray:
            value = getattr(self, name)
            values = value(unique) if callable(value) else np.full(shape, value)
            values = _as_field(name, values, shape)
            if np.any(values < 0.0):
                raise ValueError(f"{name} must be non-negative")
            return values

        median = field("sigma_median")
        if np.any(median <= 0.0):
            raise ValueError("sigma_median must be positive")
        return (
            median[inverse],
            field("scatter")[inverse],
            field("alpha_c")[inverse],
            field("alpha_s")[inverse],
        )

    def sample(
        self, *, logM: ArrayLike, rng: np.random.Generator
    ) -> SampledHaloVelocityDispersions:
        """Draw ``sigma_h`` for every halo (one normal deviate per halo)."""
        median, scatter, alpha_c, alpha_s = self._on_masses(logM)
        sigma_h = median * np.exp(scatter * rng.normal(size=median.size))
        return SampledHaloVelocityDispersions(
            sigma_h=sigma_h,
            sigma_c=alpha_c * sigma_h,
            sigma_s=alpha_s * sigma_h,
        )

    def satellite_shape(
        self, *, x: ArrayLike, c: ArrayLike, eta: float = 1.0
    ) -> FloatArray:
        """Factor on a satellite's dispersion at ``x = r / R`` in a halo of concentration ``c``.

        ``eta``: the satellites' concentration over the halo's. One everywhere
        without a radial shape.
        """
        x = np.asarray(x, dtype=float)
        if self.radial_shape is None:
            return np.ones(x.shape)
        from ..jeans import jeans_shape_sq

        return np.sqrt(jeans_shape_sq(x, c, eta))

    def mean_square_dispersion(self, *, logM: ArrayLike) -> FloatArray:
        """``<sigma_h**2>`` at each mass: ``median**2 * exp(2 scatter**2)``."""
        median, scatter, _, _ = self._on_masses(logM)
        return median**2 * np.exp(2.0 * scatter**2)

    def fourth_moment_ratio(self, *, logM: ArrayLike) -> FloatArray:
        """``<sigma_h**4> / <sigma_h**2>**2`` at each mass: ``exp(4 scatter**2)``."""
        _, scatter, _, _ = self._on_masses(logM)
        return np.exp(4.0 * scatter**2)

    def evaluate(self, *, logM: ArrayLike) -> GalaxyVelocityDispersions:
        """Residual variances ``alpha**2 <sigma_h**2>`` on ``logM``.

        Averages over the haloes of each mass and over a halo's satellites
        (see the class notes for what they do not describe).
        """
        _, _, alpha_c, alpha_s = self._on_masses(logM)
        mean_square = self.mean_square_dispersion(logM=logM)
        return GalaxyVelocityDispersions(
            sigma_c_sq=alpha_c**2 * mean_square,
            sigma_s_sq=alpha_s**2 * mean_square,
        )


def refuse_radial_shape(provider: object, model: str) -> None:
    """Raise if a velocity scheme makes the satellites' dispersion depend on radius.

    For a model that describes every galaxy of a mass by one variance and has
    nothing for the shape. annyun's own halo models no longer call it: they
    take the shape (:mod:`annyun.radial_shape`).
    """
    if getattr(provider, "radial_shape", None) is not None:
        raise NotImplementedError(
            f"{model} takes one velocity variance per mass: a scheme with "
            f"radial_shape={provider.radial_shape!r} is outside it "
            "(its one-halo pairs depend on where the satellites are)"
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
    if (
        symmetry_tolerance is None
        and isinstance(moments, _ValidatedHaloPairMoments)
        and np.asarray(moments.m10).shape == shape
    ):
        return moments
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
    return _ValidatedHaloPairMoments(**fields)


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
