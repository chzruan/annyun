"""The Jeans dispersion of tracers in an NFW halo (annyun.jeans) against direct integration."""

import numpy as np
import pytest
from scipy.integrate import quad

from annyun.jeans import jeans_shape_sq, nfw_jeans_dispersion_sq, nfw_jeans_mean_dispersion_sq


def _mu(x):
    return np.log1p(x) - x / (1.0 + x)


def _direct(x, c, eta):
    """sigma_J^2 / V_R^2 by quadrature of the Jeans integral (lengths in the halo radius)."""
    a = eta * c
    nu = lambda t: 1.0 / (a * t * (1.0 + a * t) ** 2)                         # noqa: E731
    mass = lambda t: _mu(c * t) / _mu(c)                                       # noqa: E731
    integral = quad(lambda t: nu(t) * mass(t) / t**2, x, np.inf, epsabs=0.0, epsrel=1e-11, limit=400)[0]
    return integral / nu(x)


def _direct_mean(c, eta):
    a = eta * c
    weight = lambda t: t**2 / (a * t * (1.0 + a * t) ** 2)                    # noqa: E731
    top = quad(lambda t: weight(t) * _direct(t, c, eta), 0.0, 1.0, epsabs=0.0, epsrel=1e-8, limit=200)[0]
    return top / quad(weight, 0.0, 1.0, epsabs=0.0, epsrel=1e-11)[0]


@pytest.mark.parametrize("c, eta", [(4.0, 1.0), (7.0, 1.0), (10.0, 1.0), (7.0, 0.5), (7.0, 2.0), (5.0, 1.3)])
def test_dispersion_against_the_jeans_integral(c, eta):
    radii = np.array([1.0e-3, 0.004, 0.02, 0.1, 0.3, 1.0, 1.7])
    values = nfw_jeans_dispersion_sq(radii, c, eta)
    expected = np.array([_direct(x, c, eta) for x in radii])
    np.testing.assert_allclose(values, expected, rtol=3e-6)
    assert np.all(values > 0.0)


@pytest.mark.parametrize("c, eta", [(4.0, 1.0), (10.0, 1.0), (7.0, 0.5), (7.0, 2.0)])
def test_mean_over_the_tracers_and_the_shape(c, eta):
    mean = nfw_jeans_mean_dispersion_sq(c, eta)
    assert mean == pytest.approx(_direct_mean(c, eta), rel=2e-6)
    # the shape has unit mean square over the tracers inside the halo radius
    a = eta * c
    weight = lambda t: t**2 / (a * t * (1.0 + a * t) ** 2)                    # noqa: E731
    top = quad(lambda t: weight(t) * float(jeans_shape_sq(np.array([t]), c, eta)[0]), 0.0, 1.0, epsabs=0.0, epsrel=1e-8,
               limit=200)[0]
    assert top / quad(weight, 0.0, 1.0)[0] == pytest.approx(1.0, abs=5e-6)


def test_known_values_and_the_join_of_the_two_evaluations():
    # root of the mean dispersion in units of the circular velocity at the halo radius, tracers following the mass
    for c, expected in ((4.0, 0.640), (7.0, 0.663), (10.0, 0.688)):
        assert np.sqrt(nfw_jeans_mean_dispersion_sq(c)) == pytest.approx(expected, abs=5e-4)
    shape = np.sqrt(jeans_shape_sq(np.array([0.1, 1.0]), 7.0))
    np.testing.assert_allclose(shape, [1.117, 0.839], atol=1e-3)
    # less concentrated tracers are hotter on average, more concentrated ones colder
    reference = nfw_jeans_mean_dispersion_sq(7.0)
    assert nfw_jeans_mean_dispersion_sq(7.0, 0.5) / reference == pytest.approx(1.067, abs=2e-3)
    assert nfw_jeans_mean_dispersion_sq(7.0, 2.0) / reference == pytest.approx(0.938, abs=2e-3)
    # the closed form and the tabulated integral meet smoothly (the switch is at 0.02 scale radii)
    c = 8.0
    radii = np.array([0.0199, 0.0201]) / c
    low, high = nfw_jeans_dispersion_sq(radii, c)
    slope = (np.log(high) - np.log(low)) / (np.log(radii[1]) - np.log(radii[0]))
    expected_slope = (np.log(_direct(radii[1], c, 1.0)) - np.log(_direct(radii[0], c, 1.0))) / (np.log(radii[1]) - np.log(radii[0]))
    assert slope == pytest.approx(expected_slope, abs=2e-3)


def test_far_beyond_the_halo_radius():
    # the closed form loses its digits at large radii (a small difference of large terms): the tabulated integral takes
    # over at 50 scale radii, and the two meet there
    c = 10.0
    for x in (4.0, 4.99, 5.01, 10.0, 100.0, 1000.0):
        assert float(nfw_jeans_dispersion_sq(np.array([x]), c)[0]) == pytest.approx(_direct(x, c, 1.0), rel=1e-5)
    radii = np.array([4.0, 4.9, 5.1, 30.0, 300.0])                   # a mixed array, on both sides of the switch
    np.testing.assert_allclose(nfw_jeans_dispersion_sq(radii, c), [_direct(x, c, 1.0) for x in radii], rtol=1e-5)


def test_refusals():
    with pytest.raises(ValueError, match="positive"):
        nfw_jeans_dispersion_sq(np.array([0.1]), -1.0)
    with pytest.raises(ValueError, match="positive and finite"):
        nfw_jeans_dispersion_sq(np.array([0.0, 0.1]), 5.0)
    with pytest.raises(ValueError, match="positive"):
        jeans_shape_sq(np.array([0.1]), 5.0, eta=0.0)


def test_one_concentration_per_radius():
    radii = np.array([0.05, 0.3, 0.9, 0.5])
    concentrations = np.array([4.0, 7.0, 10.0, 5.5])
    for eta in (1.0, 0.7):
        together = jeans_shape_sq(radii, concentrations, eta)
        one_by_one = np.array([float(jeans_shape_sq(np.array([x]), c, eta)[0]) for x, c in zip(radii, concentrations)])
        np.testing.assert_allclose(together, one_by_one, rtol=1e-12)
        means = nfw_jeans_mean_dispersion_sq(concentrations, eta)
        assert means.shape == (4,)
        np.testing.assert_allclose(means, [nfw_jeans_mean_dispersion_sq(c, eta) for c in concentrations], rtol=1e-12)
