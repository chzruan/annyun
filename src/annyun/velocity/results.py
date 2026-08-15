"""Pairwise-velocity result containers and their density algebra.

Raw moment densities are accumulated first and normalized exactly once, here:
that is what makes mixing masses or channels contribute their between-component
variance automatically instead of by special case.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._algebra import _as_field, raw_to_central_moments, validate_variance

if TYPE_CHECKING:
    from ..streaming import GalaxyStreamingModel


FloatArray = NDArray[np.float64]
_HIGHER_CENTRAL_NAMES = ("c30", "c12", "c40", "c22", "c04")
_HIGHER_RAW_NAMES = ("m30", "m12", "m40", "m22", "m04")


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
    support: NDArray[np.bool_] | None = None
    source: str = "point-grid"

    @property
    def supported(self) -> NDArray[np.bool_]:
        """Radial bins the producing model declares it can predict.

        A model with restricted coverage -- the binned reduction, whose
        unsupported-cell policy can mask whole radial slabs -- reports it here
        rather than through :attr:`assumptions`, which carries provenance, not
        data the caller has to have.
        """
        if self.support is None:
            return np.ones(np.asarray(self.r).shape, dtype=bool)
        return self.support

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
        # Deferred: streaming depends on these result types, so importing it
        # at module scope would be a cycle. This is the one direction
        # inversion in the package -- a low-level result offering a
        # convenience constructor for a higher-level model.
        from ..streaming import GalaxyStreamingModel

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
    if not np.all(np.isfinite(mu)):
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
    if not np.all(np.isfinite(D_array)):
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
            if not np.all(np.isfinite(values)):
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
