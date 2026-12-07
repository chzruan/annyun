"""Velocity dispersion against radius inside an NFW halo, from the Jeans equation with isotropic orbits.

A population of tracers (the satellites) with number density ``nu`` in equilibrium inside a halo of mass profile
``M(<r)`` has the one-dimensional velocity dispersion

    sigma_J^2(r) = 1 / nu(r)  *  int_r^inf  nu(t) G M(<t) / t^2  dt .

Here the halo is an NFW profile of concentration ``c`` and radius ``R`` (its mass ``M`` inside ``R``), continued beyond
``R`` for the integral, and the tracers follow an NFW profile of concentration ``eta * c`` (``eta = 1``: the tracers
follow the mass). Radii are in units of ``R`` and dispersions in units of ``V_R^2 = G M / R``.

For ``eta = 1`` the dispersion has a closed form (Lokas & Mamon 2001, MNRAS 321, 155), and so has its mean over the
tracers inside ``R``; for other ``eta`` both are one-dimensional integrals, done here on a fixed logarithmic grid.

``jeans_shape_sq`` is the dispersion in units of that mean: a shape with unit mean square over the satellites of a
halo. Multiplying a satellite's velocity dispersion by this shape makes it depend on the satellite's place in the halo
without changing the dispersion averaged over the halo's satellites.

The radii and the concentration may be arrays that broadcast against each other (one concentration per satellite, for
example); ``eta`` is one number.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import spence

__all__ = [
    "nfw_jeans_dispersion_sq",
    "nfw_jeans_mean_dispersion_sq",
    "jeans_shape_sq",
]

# The closed form is a small difference of larger terms at both ends: it is used between these radii (in scale radii),
# where it is good to 1e-8 or better, and the grid elsewhere (good to about 2e-6 everywhere).
_CLOSED_FROM, _CLOSED_TO = 0.02, 50.0
_GRID = (1.0e-7, 1.0e7, 28001)   # the logarithmic grid of the integrals, in tracer scale radii


def _mu(x):
    x = np.asarray(x, dtype=float)
    return np.log1p(x) - x / (1.0 + x)


def _dilog(z):
    """The dilogarithm Li_2(z) for real z <= 1."""
    return spence(1.0 - np.asarray(z, dtype=float))


def _outer_integral_closed(y):
    """F(y) = int_y^inf mu(t) / (t^3 (1 + t)^2) dt, the closed form (accurate between ``_CLOSED_FROM`` and ``_CLOSED_TO``)."""
    y = np.asarray(y, dtype=float)
    log1p = np.log1p(y)
    bracket = (np.pi**2 - np.log(y) - 1.0 / y - 1.0 / (1.0 + y) ** 2 - 6.0 / (1.0 + y)
               + (1.0 + 1.0 / y**2 - 4.0 / y - 2.0 / (1.0 + y)) * log1p + 3.0 * log1p**2 + 6.0 * _dilog(-y))
    return 0.5 * bracket


@lru_cache(maxsize=8)
def _grid_integral(eta):
    """F(y) = int_y^inf mu(t / eta) / (t^3 (1 + t)^2) dt on the logarithmic grid (t in tracer scale radii).

    Kept for the last few values of ``eta``; the arrays returned must not be changed. Third array: the running integral
    int_0^y t^2 F(t) dt on the same grid.
    """
    lo, hi, n = _GRID
    t = np.geomspace(lo, hi, n)
    integrand = _mu(t / eta) / (t**2 * (1.0 + t) ** 2)          # times dt = t dln t
    dln = np.log(t[1] / t[0])
    # Simpson-like accuracy is not needed: the integrand is smooth in ln t and the step is 1e-3
    steps = 0.5 * (integrand[1:] + integrand[:-1]) * dln
    tail = (np.log(hi / eta) - 0.75) / (4.0 * hi**4)             # beyond the grid: mu ~ ln(t / eta) - 1, integrand ~ mu / t^5
    values = np.concatenate([np.cumsum(steps[::-1])[::-1], [0.0]]) + tail
    integrand = t**3 * values                                     # t^2 F dt = t^3 F dln t
    running = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * dln)]) + lo**3 * values[0] / 3.0
    for array in (t, values, running):
        array.setflags(write=False)
    return t, values, running


def _outer_integral(y, eta):
    """F(y) for any ``eta``; the closed form where it is accurate and the tracers follow the mass."""
    y = np.asarray(y, dtype=float)
    closed = (y >= _CLOSED_FROM) & (y <= _CLOSED_TO) if eta == 1.0 else np.zeros(y.shape, bool)
    if eta == 1.0 and np.all(closed):
        return _outer_integral_closed(y)
    t, values, _ = _grid_integral(float(eta))
    if np.any(y < t[0]) or np.any(y > t[-1]):
        raise ValueError("radius outside the range of the Jeans integral")
    out = np.exp(np.interp(np.log(y), np.log(t), np.log(values)))
    if eta == 1.0:
        out = np.where(closed, _outer_integral_closed(np.where(closed, y, 1.0)), out)
    return out


def _check(x, c, eta):
    x = np.asarray(x, dtype=float)
    c, eta = np.asarray(c, dtype=float), float(eta)
    if not (np.all(np.isfinite(c)) and np.all(c > 0.0) and np.isfinite(eta) and eta > 0.0):
        raise ValueError("the concentration and eta must be positive")
    if np.any(~np.isfinite(x)) or np.any(x <= 0.0):
        raise ValueError("radii must be positive and finite")
    return x, c, eta


def nfw_jeans_dispersion_sq(x, c, eta=1.0):
    """``sigma_J^2 / V_R^2`` at radii ``x = r / R`` for a halo of concentration ``c``.

    ``eta``: the tracers' concentration over the halo's (1: the tracers follow the mass).
    """
    x, c, eta = _check(x, c, eta)
    y = eta * c * x                                              # in tracer scale radii
    return eta * c / _mu(c) * y * (1.0 + y) ** 2 * _outer_integral(y, eta)


def nfw_jeans_mean_dispersion_sq(c, eta=1.0):
    """The mean of ``sigma_J^2 / V_R^2`` over the tracers inside the halo radius."""
    _, c, eta = _check(1.0, c, eta)
    a = eta * c
    if eta == 1.0:
        # int_0^c y^2 F(y) dy by parts: c^3 F(c) / 3 + [B(c) - B(0)] / 3, B(y) = -ln(1 + y) / (1 + y) - 1 / (2 (1 + y)^2)
        primitive = lambda y: -np.log1p(y) / (1.0 + y) - 0.5 / (1.0 + y) ** 2          # noqa: E731
        integral = (c**3 * _outer_integral(c, 1.0) + primitive(c) - primitive(0.0)) / 3.0
        mean = c / _mu(c) * integral / _mu(c)
    else:
        t, _, running = _grid_integral(eta)
        if np.any(a < t[0]) or np.any(a > t[-1]):
            raise ValueError("concentration outside the range of the Jeans integral")
        integral = np.exp(np.interp(np.log(a), np.log(t), np.log(running)))
        mean = a / _mu(c) * integral / _mu(a)
    return float(mean) if np.ndim(mean) == 0 else mean


def jeans_shape_sq(x, c, eta=1.0):
    """``S^2(x) = sigma_J^2(x) / <sigma_J^2>``: the Jeans dispersion in units of its mean over the tracers inside ``R``.

    Its mean over the tracers of a halo is one. ``x = r / R``; values beyond the halo radius are returned too (the
    profile is continued), but the tracers of the mean are those inside ``R``.
    """
    return nfw_jeans_dispersion_sq(x, c, eta) / nfw_jeans_mean_dispersion_sq(c, eta)
