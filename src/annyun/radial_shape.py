"""A satellite velocity dispersion that depends on the satellite's place in its halo: what the halo models need.

The scheme (:class:`annyun.velocity.HaloDispersionVelocityBias` with ``radial_shape="jeans"``, and the mock side in
:func:`annyun.populate.populate_hod`) gives a satellite at offset ``x`` from the centre of its halo of radius ``R`` an
isotropic Gaussian velocity about the halo with the one-dimensional variance

    sigma_s^2 * S^2(|x| / R)

where ``S^2`` is the Jeans shape of :mod:`annyun.jeans` (isotropic orbits of NFW tracers in an NFW halo), of unit mean
over the satellites of the halo, so that ``sigma_s^2`` stays the variance averaged over a halo's satellites.

Pairs of galaxies in one halo select satellites at particular radii, so their relative velocity is not described by that
average. For one halo, with the satellite profile ``u`` (unit integral) and ``*`` the convolution in three dimensions:

central-satellite pairs at separation ``r``
    the satellite sits at ``r``: the pair's variance per component is ``sigma_c^2 + sigma_s^2 S^2(r / R)``.

satellite-satellite pairs at separation ``r``
    the pair's variance is ``sigma_s^2 (S_1^2 + S_2^2)`` with the two satellites at ``x_1`` and ``x_2 = x_1 + r``. Its
    mean and mean square over the pairs at that separation are

        <S_1^2 + S_2^2>     = 2 A(r),                A = (u S^2 * u) / (u * u)
        <(S_1^2 + S_2^2)^2> = 2 B(r) + 2 C(r),       B = (u S^4 * u) / (u * u),   C = (u S^2 * u S^2) / (u * u)

The residual velocities are isotropic, so the radial and the transverse moments of a one-halo pair are equal: with ``v``
the pair's variance, ``m20 = m02 = <v>``, ``m40 = m04 = 3 <v^2>``, ``m22 = <v^2>``, and the odd moments vanish.

A galaxy paired with one in another halo keeps the variance averaged over its halo, ``sigma_s^2``, but its velocity is a
mixture of Gaussians of different variances: its fourth moment is ``3 sigma_s^4 <S^4>`` instead of ``3 sigma_s^4``, with
``<S^4>`` the mean over the halo's satellites (:func:`jeans_shape_fourth_moment`).

Everything here is a function of the radius in units of the satellites' scale radius, ``y = c_sat |x| / R``, for one
ratio ``eta`` of the satellites' concentration to the halo's: the Jeans dispersion is then ``g(y)`` times a factor that
depends on the halo only. ``g`` and three of its integrals are tabulated once per ``eta`` and the convolutions are
one-dimensional integrals over the place of one satellite, the integral over the other one being a difference of a
tabulated function (for an NFW profile ``int t u(t) dt`` is elementary).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import threading

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline

from .jeans import _outer_integral
from .profiles import NFWProfile

__all__ = [
    "RADIAL_SHAPES",
    "OneHaloShapeMoments",
    "jeans_shape_fourth_moment",
    "nfw_concentration_ratio",
    "one_halo_shape_moments",
    "profile_shape_moments",
    "radial_shape_of",
]

FloatArray = NDArray[np.float64]

#: the radial shapes the halo models know
RADIAL_SHAPES = ("jeans",)

# The table of g: radii in units of the satellites' scale radius. Satellite concentrations must lie inside it, and
# 1e-6 of them too (the smallest radius at which the shape is read, as in populate_hod).
_TABLE_RANGE = (1.0e-7, 1.0e4)
_TABLE_SIZE = 8001
_MIN_X = 1.0e-6          # the shape is read no closer to the centre than this fraction of the halo radius
_MAX_PAIR_CONCENTRATION = 100.0     # the satellite-pair integrals are checked up to this satellite concentration
_CHUNK_ELEMENTS = 2_000_000


def _mu(x):
    x = np.asarray(x, dtype=float)
    return np.log1p(x) - x / (1.0 + x)


class _ShapeTable:
    """An unnormalised shape ``g(y)`` of the satellites' variance and the integrals of it that the models need.

    ``y``: radius in units of the satellites' scale radius. For satellites of concentration ``a`` (their halo radius is
    at ``y = a``) the shape of unit mean is ``S^2(y) = g(y) / mean(a)``, ``mean(a) = K1(a) / mu(a)``, with

        H1(y) = int_0^y g(t) / (1 + t)^2 dt          (t u(t) S^2 up to constants: the inner integral of a convolution)
        K1(y) = int_0^y g(t) t / (1 + t)^2 dt        (the mean of g over the satellites inside y, times mu(y))
        K2(y) = int_0^y g(t)^2 t / (1 + t)^2 dt      (the same for g^2)

    The integrals are those of cubic splines in ``ln y``; below the first node all three are taken as zero.
    """

    def __init__(self, y: ArrayLike, g: ArrayLike) -> None:
        y = np.asarray(y, dtype=float)
        g = np.asarray(g, dtype=float)
        if y.ndim != 1 or y.shape != g.shape or np.any(np.diff(y) <= 0.0) or y[0] <= 0.0:
            raise ValueError("the shape table needs increasing positive radii and one value at each")
        if not np.all(np.isfinite(g)) or np.any(g <= 0.0):
            raise ValueError("the tabulated shape must be positive and finite")
        ln_y = np.log(y)
        weight = y / (1.0 + y) ** 2                              # dt = t dln t
        self.y_min, self.y_max = float(y[0]), float(y[-1])
        self._ln_g = CubicSpline(ln_y, np.log(g))
        self._H1 = CubicSpline(ln_y, g * weight).antiderivative()
        self._K1 = CubicSpline(ln_y, g * weight * y).antiderivative()
        self._K2 = CubicSpline(ln_y, g * g * weight * y).antiderivative()

    def _ln(self, y: ArrayLike) -> FloatArray:
        return np.log(np.clip(np.asarray(y, dtype=float), self.y_min, self.y_max))

    def g(self, y: ArrayLike) -> FloatArray:
        return np.exp(self._ln_g(self._ln(y)))

    def H1(self, y: ArrayLike) -> FloatArray:
        return self._H1(self._ln(y))

    def K1(self, y: ArrayLike) -> FloatArray:
        return self._K1(self._ln(y))

    def K2(self, y: ArrayLike) -> FloatArray:
        return self._K2(self._ln(y))

    def check_concentration(self, a: FloatArray) -> None:
        if np.any(a * _MIN_X < self.y_min) or np.any(a > self.y_max):
            raise ValueError(
                "satellite concentrations must lie between "
                f"{self.y_min / _MIN_X:g} and {self.y_max:g} for the radial shape of their dispersion"
            )

    def norm(self, a: ArrayLike) -> FloatArray:
        """``1 / mean(a)``: ``S^2(y) = norm(a) * g(y)`` has unit mean over the satellites of concentration ``a``."""
        return _mu(a) / self.K1(a)

    def fourth_moment(self, a: ArrayLike) -> FloatArray:
        """``<S^4>`` over the satellites of concentration ``a``."""
        return self.K2(a) * _mu(a) / self.K1(a) ** 2


@lru_cache(maxsize=4)
def _jeans_table(eta: float) -> _ShapeTable:
    """The Jeans shape for satellites of ``eta`` times their halo's concentration (kept for the last few ``eta``)."""
    y = np.geomspace(*_TABLE_RANGE, _TABLE_SIZE)
    # The Jeans dispersion of annyun.jeans is y (1 + y)^2 F(y; eta) times a factor of the halo. F is read at the
    # table's own radii: going through a halo of concentration 1 / eta would multiply them by eta * (1 / eta), which
    # is not always one in floating point and then leaves the first node outside the range of F.
    return _ShapeTable(y, y * (1.0 + y) ** 2 * _outer_integral(y, eta))


def _table(radial_shape: str, eta: float) -> _ShapeTable:
    if radial_shape not in RADIAL_SHAPES:
        raise ValueError(f"radial_shape must be one of {RADIAL_SHAPES}; got {radial_shape!r}")
    eta = float(eta)
    if not np.isfinite(eta) or eta <= 0.0:
        raise ValueError("eta must be positive and finite")
    return _jeans_table(eta)


def radial_shape_of(provider: object) -> str | None:
    """The radial shape a velocity scheme declares through its ``radial_shape`` attribute; ``None`` without one.

    Raises ``ValueError`` for a shape the halo models do not know, so that no model ignores one silently.
    """
    shape = getattr(provider, "radial_shape", None)
    if shape is None:
        return None
    if shape not in RADIAL_SHAPES:
        raise ValueError(
            f"radial_shape must be None or one of {RADIAL_SHAPES}; got {shape!r}"
        )
    return shape


def jeans_shape_fourth_moment(c: ArrayLike, eta: float = 1.0) -> FloatArray:
    """``<S^4>`` of the Jeans shape over the satellites of a halo of concentration ``c``.

    ``eta``: the satellites' concentration over the halo's. The factor on the fourth moment of a satellite's own
    velocity when its variance depends on its place (one where it does not); between 1.01 and 1.1 for ``eta = 1``
    and concentrations from 4 to 15, and larger for less concentrated satellites.
    """
    table = _table("jeans", eta)
    a = float(eta) * np.asarray(c, dtype=float)
    if not np.all(np.isfinite(a)) or np.any(a <= 0.0):
        raise ValueError("the concentration must be positive and finite")
    table.check_concentration(a)
    return table.fourth_moment(a)


@dataclass(frozen=True)
class OneHaloShapeMoments:
    """Moments of the radial shape over the galaxy pairs of one halo, per halo mass and separation.

    ``central_satellite``, ``satellite_mean``, ``satellite_square`` and ``satellite_product`` have shape
    ``(N_M, N_r)``: ``S^2(r / R)`` and the ``A``, ``B`` and ``C`` of the module docstring. Where a halo has no such
    pairs they hold a finite filler that multiplies a zero pair weight: the shape at the halo radius for
    central-satellite pairs beyond it, one for satellite pairs beyond twice the halo radius.
    ``halo_fourth_moment``, shape ``(N_M,)``, is ``<S^4>`` over the satellites of a halo.
    """

    radial_shape: str
    central_satellite: FloatArray
    satellite_mean: FloatArray
    satellite_square: FloatArray
    satellite_product: FloatArray
    halo_fourth_moment: FloatArray

    def pair_variance_moments(
        self, channel: str, sigma_c_sq: ArrayLike, sigma_s_sq: ArrayLike
    ) -> tuple[FloatArray, FloatArray]:
        """Mean and mean square of a one-halo pair's variance per component, shape ``(N_M, N_r)``.

        ``sigma_c_sq`` and ``sigma_s_sq``, shape ``(N_M,)``: the central's variance and the variance averaged over a
        halo's satellites. ``channel``: ``"cs"``, ``"sc"`` or ``"ss"``.
        """
        sigma_c_sq = np.asarray(sigma_c_sq, dtype=float)[:, None]
        sigma_s_sq = np.asarray(sigma_s_sq, dtype=float)[:, None]
        if channel in ("cs", "sc"):
            variance = sigma_c_sq + sigma_s_sq * self.central_satellite
            return variance, variance**2
        if channel == "ss":
            return (
                2.0 * sigma_s_sq * self.satellite_mean,
                sigma_s_sq**2 * (2.0 * self.satellite_square + 2.0 * self.satellite_product),
            )
        raise ValueError("one-halo channel must be 'cs', 'sc', or 'ss'")

    def satellite_fourth_excess(self, sigma_s_sq: ArrayLike) -> FloatArray:
        """``sigma_s^4 (<S^4> - 1)``: what the shape adds to ``E[v_x^4] / 3 = E[v_x^2 v_y^2]`` of a satellite's own
        velocity, beyond the Gaussian ``sigma_s^4``. Shape ``(N_M,)``."""
        return np.asarray(sigma_s_sq, dtype=float) ** 2 * (self.halo_fourth_moment - 1.0)


_MOMENTS_CACHE: OrderedDict[str, OneHaloShapeMoments] = OrderedDict()
_MOMENTS_CACHE_SIZE = 8
_MOMENTS_CACHE_LOCK = threading.Lock()


def one_halo_shape_moments(
    r: ArrayLike,
    *,
    radius: ArrayLike,
    concentration: ArrayLike,
    eta: float = 1.0,
    radial_shape: str = "jeans",
    quadrature_points: int = 48,
    _shape_table: _ShapeTable | None = None,
) -> OneHaloShapeMoments:
    """The moments of the radial shape over the one-halo pairs at separations ``r``, for each halo.

    Parameters
    ----------
    r : (N_r,)
        Separations, in the unit of ``radius``.
    radius, concentration : (N_M,)
        Halo radius and the concentration of the satellites' NFW profile (cut at the halo radius): what
        ``NFWProfile.c_and_R`` returns.
    eta : float
        The satellites' concentration over the halo's (``NFWProfile.concentration_bias``).
    quadrature_points : int
        Gauss-Legendre points per panel of the integral over the place of one satellite (five panels, split where
        the limits of the inner integral change branch and at the scale radius). Accuracy of the three
        satellite-pair ratios against 3000 points, for separations from ``1e-5 R`` to ``2 R``: with 48 points 1e-6
        for satellite concentrations up to 30, 4e-6 up to 60 and 3e-4 up to 100; with 32 points 3e-6 and with 16
        points 1e-4, both up to 15. Satellite concentrations above 100 are refused: the integrals lose accuracy
        there (per cent at 1000).

    The last results are kept (by the values of the arguments), so a model rebuilt with the same haloes does not
    repeat the integrals.
    """
    r = np.asarray(r, dtype=float)
    radius = np.asarray(radius, dtype=float)
    a = np.asarray(concentration, dtype=float)
    if r.ndim != 1 or r.size == 0 or np.any(~np.isfinite(r)) or np.any(r <= 0.0):
        raise ValueError("separations must be a 1D array of positive finite values")
    if radius.ndim != 1 or radius.shape != a.shape:
        raise ValueError("radius and concentration must be 1D arrays of one length")
    if np.any(~np.isfinite(radius)) or np.any(radius <= 0.0) or np.any(~np.isfinite(a)) or np.any(a <= 0.0):
        raise ValueError("halo radii and satellite concentrations must be positive and finite")
    n_q = int(quadrature_points)
    if n_q < 4:
        raise ValueError("quadrature_points must be at least 4")
    table = _table(radial_shape, eta) if _shape_table is None else _shape_table
    table.check_concentration(a)
    if np.any(a > _MAX_PAIR_CONCENTRATION):
        raise ValueError(
            f"satellite concentrations above {_MAX_PAIR_CONCENTRATION:g} are outside the range in which the "
            "satellite-pair integrals of the radial shape are accurate"
        )

    key = None
    if _shape_table is None:
        digest = hashlib.sha1()
        for array in (r, radius, a):
            digest.update(np.ascontiguousarray(array).tobytes())
        digest.update(repr((radial_shape, float(eta), n_q, r.size, a.size)).encode())
        key = digest.hexdigest()
        with _MOMENTS_CACHE_LOCK:
            cached = _MOMENTS_CACHE.get(key)
            if cached is not None:
                _MOMENTS_CACHE.move_to_end(key)
                return cached

    norm = table.norm(a)
    t = r[None, :] / radius[:, None]                             # separation over the halo radius
    central_satellite = norm[:, None] * table.g(a[:, None] * np.clip(t, _MIN_X, 1.0))

    nodes, weights = np.polynomial.legendre.leggauss(n_q)
    mean = np.ones(t.shape)
    square = np.ones(t.shape)
    product = np.ones(t.shape)
    step = max(1, _CHUNK_ELEMENTS // (r.size * 5 * n_q))
    for start in range(0, a.size, step):
        rows = slice(start, min(start + step, a.size))
        a_rows = a[rows, None]
        norm_rows = norm[rows, None, None]
        has_pairs = t[rows] < 2.0
        rho = np.where(has_pairs, a_rows * t[rows], a_rows)      # separation in scale radii (filler without pairs)
        # The integrand over the place y of the first satellite is smooth in pieces only: the limits of the inner
        # integral change branch at y = a - rho (the upper limit reaches the halo radius), y = rho (|rho - y|) and
        # y = rho - a (the shells start to overlap). A fifth panel ends at the scale radius (y = 1), where the
        # profile's weight 1 / (1 + y)^2 turns over: without it a concentrated halo has that turn-over inside one
        # long panel (errors of 1e-4 at small separations for a concentration of 15, of 4 per cent for 200).
        full = np.broadcast_to(a_rows, rho.shape)
        breaks = np.sort(
            np.stack(
                [
                    np.clip(full - rho, 0.0, full),
                    np.clip(rho, 0.0, full),
                    np.clip(rho - full, 0.0, full),
                    np.minimum(1.0, full),
                ],
                axis=-1,
            ),
            axis=-1,
        )
        edges = np.concatenate([np.zeros(rho.shape + (1,)), breaks, full[..., None]], axis=-1)
        half = 0.5 * (edges[..., 1:] - edges[..., :-1])
        middle = 0.5 * (edges[..., 1:] + edges[..., :-1])
        y = (middle[..., None] + half[..., None] * nodes).reshape(rho.shape + (-1,))
        measure = (half[..., None] * weights).reshape(y.shape) / (1.0 + y) ** 2      # y u(y) dy up to a constant
        lower = np.abs(rho[..., None] - y)
        upper = np.minimum(rho[..., None] + y, full[..., None])
        reach = upper > lower                                    # the second satellite can sit at this separation
        plain = np.where(reach, (upper - lower) / ((1.0 + upper) * (1.0 + lower)), 0.0)          # int t u(t) dt
        shaped = np.where(reach, table.H1(upper) - table.H1(lower), 0.0) * norm_rows             # int t u(t) S^2 dt
        shape_sq = norm_rows * table.g(np.maximum(y, _MIN_X * full[..., None]))
        pairs = np.sum(measure * plain, axis=-1)
        use = has_pairs & (pairs > 0.0)
        pairs = np.where(use, pairs, 1.0)
        mean[rows] = np.where(use, np.sum(measure * shape_sq * plain, axis=-1) / pairs, 1.0)
        square[rows] = np.where(use, np.sum(measure * shape_sq**2 * plain, axis=-1) / pairs, 1.0)
        product[rows] = np.where(use, np.sum(measure * shape_sq * shaped, axis=-1) / pairs, 1.0)

    result = OneHaloShapeMoments(
        radial_shape=radial_shape,
        central_satellite=central_satellite,
        satellite_mean=mean,
        satellite_square=square,
        satellite_product=product,
        halo_fourth_moment=table.fourth_moment(a),
    )
    for name in ("central_satellite", "satellite_mean", "satellite_square", "satellite_product", "halo_fourth_moment"):
        getattr(result, name).setflags(write=False)
    if key is not None:
        with _MOMENTS_CACHE_LOCK:
            _MOMENTS_CACHE[key] = result
            while len(_MOMENTS_CACHE) > _MOMENTS_CACHE_SIZE:
                _MOMENTS_CACHE.popitem(last=False)
    return result


def nfw_concentration_ratio(radial_shape: str, profile: object) -> float:
    """``eta`` of a model's satellite profile, after checking that the profile is one the shape is defined for.

    The Jeans shape is that of NFW tracers in an NFW halo, and its unit mean holds over satellites that follow that
    density: a profile that is not an :class:`~annyun.profiles.NFWProfile`, or a subclass that replaces its density
    (``u_r`` or ``u_k``), is refused. A subclass may change the concentrations. ``eta`` is read from
    ``profile.concentration_bias``, as :func:`annyun.populate.populate_hod` does: the halo's own concentration is
    taken as the satellites' (``profile.c_and_R``) over ``eta``.
    """
    if radial_shape not in RADIAL_SHAPES:
        raise ValueError(f"radial_shape must be one of {RADIAL_SHAPES}; got {radial_shape!r}")
    kind = type(profile)
    if not isinstance(profile, NFWProfile):
        reason = f"not {kind.__name__}"
    elif kind.u_r is not NFWProfile.u_r or kind.u_k is not NFWProfile.u_k:
        reason = f"and {kind.__name__} replaces its density (u_r or u_k)"
    else:
        return float(profile.concentration_bias)
    raise NotImplementedError(
        f"radial_shape={radial_shape!r} is the dispersion of satellites on an NFW profile, normalised over "
        f"them: it needs an annyun.NFWProfile, {reason}"
    )


def profile_shape_moments(
    radial_shape: str,
    profile: object,
    *,
    r: ArrayLike,
    logM: ArrayLike,
    z: float,
    cosmo: object,
    quadrature_points: int = 48,
) -> OneHaloShapeMoments:
    """:func:`one_halo_shape_moments` for the haloes of masses ``logM`` and the satellite profile of a model.

    Any profile but an NFW one is refused (:func:`nfw_concentration_ratio`).
    """
    eta = nfw_concentration_ratio(radial_shape, profile)
    concentration, radius = profile.c_and_R(np.asarray(logM, dtype=float), z, cosmo)
    return one_halo_shape_moments(
        r,
        radius=radius,
        concentration=concentration,
        eta=eta,
        radial_shape=radial_shape,
        quadrature_points=quadrature_points,
    )
