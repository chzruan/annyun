import numpy as np
import pytest
from scipy.stats import norm, norminvgauss

from annyun.velocity_moments import LOSVelocityMoments
from annyun.velocity_pdf import (
    gaussian_pdf,
    nig_parameters_from_los,
    nig_parameters_from_moments,
    nig_pdf,
)


def test_nig_analytic_parameters_reproduce_target_moments():
    mean = -50.0
    variance = 300.0**2
    gamma1 = -0.6
    gamma2 = 1.5
    parameters = nig_parameters_from_moments(
        mean=mean,
        c2=variance,
        c3=gamma1 * variance**1.5,
        c4=(gamma2 + 3.0) * variance**2,
    )

    assert parameters.nig
    assert not parameters.gaussian
    a = float(parameters.alpha * parameters.delta)
    b = float(parameters.beta * parameters.delta)
    recovered = norminvgauss.stats(
        a,
        b,
        loc=float(parameters.location),
        scale=float(parameters.delta),
        moments="mvsk",
    )

    assert recovered[0] == pytest.approx(mean, rel=2e-12)
    assert recovered[1] == pytest.approx(variance, rel=2e-12)
    assert recovered[2] == pytest.approx(gamma1, rel=2e-12)
    assert recovered[3] == pytest.approx(gamma2, rel=2e-12)


def test_nig_density_matches_scipy_and_normalizes():
    parameters = nig_parameters_from_moments(
        mean=-80.0,
        c2=240.0**2,
        c3=-0.5 * 240.0**3,
        c4=4.2 * 240.0**4,
    )
    velocity = np.linspace(-6000.0, 6000.0, 240_001)
    density = nig_pdf(velocity, parameters)
    expected = norminvgauss.pdf(
        velocity,
        float(parameters.alpha * parameters.delta),
        float(parameters.beta * parameters.delta),
        loc=float(parameters.location),
        scale=float(parameters.delta),
    )

    np.testing.assert_allclose(density, expected, rtol=2e-12, atol=1e-300)
    assert np.trapezoid(density, velocity) == pytest.approx(1.0, abs=2e-8)


def test_nig_gaussian_limit_is_exact_and_broadcasts():
    mean = np.array([-10.0, 20.0])
    variance = np.array([4.0, 9.0])
    parameters = nig_parameters_from_moments(
        mean=mean,
        c2=variance,
        c3=np.zeros(2),
        c4=3.0 * variance**2,
    )
    velocity = np.array([-9.0, 23.0])

    np.testing.assert_array_equal(parameters.gaussian, [True, True])
    np.testing.assert_array_equal(parameters.nig, [False, False])
    np.testing.assert_allclose(
        nig_pdf(velocity, parameters),
        norm.pdf(velocity, loc=mean, scale=np.sqrt(variance)),
    )
    np.testing.assert_allclose(
        gaussian_pdf(velocity, mean=mean, variance=variance),
        norm.pdf(velocity, loc=mean, scale=np.sqrt(variance)),
    )


def test_nig_feasibility_is_strict_with_explicit_fallback_status():
    # gamma2=1 is below the NIG boundary (5/3)*gamma1^2 for gamma1=1.
    fields = dict(mean=0.0, c2=4.0, c3=8.0, c4=64.0)
    with pytest.raises(ValueError, match="outside the finite NIG domain"):
        nig_parameters_from_moments(**fields)

    fallback = nig_parameters_from_moments(**fields, invalid="gaussian")
    assert fallback.gaussian
    assert fallback.fallback
    assert not fallback.nig


def test_nig_rejects_zero_variance_and_incomplete_los_moments():
    with pytest.raises(ValueError, match="deterministic zero-velocity"):
        nig_parameters_from_moments(mean=0.0, c2=0.0, c3=0.0, c4=0.0)

    second_order = LOSVelocityMoments(
        mean=np.zeros(1),
        c2=np.ones(1),
        c3=None,
        c4=None,
    )
    with pytest.raises(ValueError, match="through fourth order"):
        nig_parameters_from_los(second_order)


def test_nig_los_adapter_preserves_array_shape():
    variance = np.array([[100.0, 225.0], [400.0, 625.0]])
    los = LOSVelocityMoments(
        mean=np.arange(4, dtype=float).reshape(2, 2),
        c2=variance,
        c3=-0.4 * variance**1.5,
        c4=4.0 * variance**2,
    )

    parameters = nig_parameters_from_los(los)

    assert parameters.alpha.shape == (2, 2)
    assert np.all(parameters.nig)
    assert np.all(parameters.valid)


def test_nig_density_reflects_when_odd_moments_are_reversed():
    velocity = np.linspace(-8.0, 8.0, 1001)
    forward = nig_parameters_from_moments(
        mean=-0.7,
        c2=2.0,
        c3=-0.4 * 2.0**1.5,
        c4=4.2 * 2.0**2,
    )
    reversed_pair = nig_parameters_from_moments(
        mean=0.7,
        c2=2.0,
        c3=0.4 * 2.0**1.5,
        c4=4.2 * 2.0**2,
    )

    np.testing.assert_allclose(
        nig_pdf(velocity, reversed_pair),
        nig_pdf(-velocity, forward),
        rtol=3e-14,
        atol=3e-14,
    )


# --------------------------------------------------------------------- #
# conditioning of the NIG density as the moments approach Gaussian
# --------------------------------------------------------------------- #

def _matched(gamma1, gamma2, velocity, variance=1.0e4):
    from annyun.velocity_pdf import nig_parameters_from_moments

    return nig_parameters_from_moments(
        mean=np.zeros_like(velocity),
        c2=np.full_like(velocity, variance),
        c3=np.full_like(velocity, gamma1 * variance**1.5),
        c4=np.full_like(velocity, (gamma2 + 3.0) * variance**2),
    )


def test_nig_density_approaches_the_gaussian_without_a_numerical_floor():
    """The NIG argument grows like zeta = 9 / (3*gamma2 - 4*gamma1**2).

    Written as ``delta*gamma + beta*d - alpha*radius`` the exponent subtracts
    two terms of order zeta whose difference is O(1), and ``scipy``'s ``kve``
    returns NaN above an argument of ~1.1e9, so near-Gaussian bins used to lose
    precision and then fail outright.
    """
    from scipy.stats import norm
    from annyun.velocity_pdf import nig_pdf

    velocity = np.linspace(-400.0, 400.0, 201)
    gaussian = norm.pdf(velocity, 0.0, 100.0)
    previous = np.inf
    for gamma2 in (1.0e-3, 1.0e-5, 1.0e-7, 1.0e-9):
        density = nig_pdf(velocity, _matched(0.0, gamma2, velocity))
        assert np.all(np.isfinite(density))
        error = np.max(np.abs(density - gaussian)) / gaussian.max()
        # The residual is the physical gamma2/8 shape difference, not noise.
        assert error == pytest.approx(gamma2 / 8.0, rel=0.05)
        assert error < previous
        previous = error


def test_nig_density_stays_finite_far_into_the_gaussian_limit():
    from scipy.stats import norm
    from annyun.velocity_pdf import nig_pdf

    velocity = np.linspace(-400.0, 400.0, 201)
    gaussian = norm.pdf(velocity, 0.0, 100.0)
    for gamma2 in (1.0e-11, 1.0e-13):
        density = nig_pdf(velocity, _matched(0.0, gamma2, velocity))
        assert np.all(np.isfinite(density))
        np.testing.assert_allclose(density, gaussian, rtol=1e-12, atol=1e-300)


@pytest.mark.parametrize(
    "gamma1, gamma2",
    [(0.8, 2.0), (0.5, 1.5), (0.1, 0.3), (0.01, 0.02), (1.0e-3, 2.0e-3)],
)
def test_nig_density_matches_scipy_norminvgauss(gamma1, gamma2):
    from scipy.stats import norminvgauss
    from annyun.velocity_pdf import nig_pdf

    velocity = np.linspace(-400.0, 400.0, 201)
    parameters = _matched(gamma1, gamma2, velocity)
    alpha, beta, delta, location = (
        float(np.asarray(getattr(parameters, name))[0])
        for name in ("alpha", "beta", "delta", "location")
    )
    reference = norminvgauss.pdf(
        velocity, alpha * delta, beta * delta, loc=location, scale=delta
    )
    np.testing.assert_allclose(nig_pdf(velocity, parameters), reference, rtol=1e-11)


def test_log_kve_matches_scipy_below_the_asymptotic_switch():
    from scipy import special
    from annyun.velocity_pdf import _log_kve_one

    z = np.geomspace(1.0e-3, 1.0e9, 400)
    np.testing.assert_allclose(
        _log_kve_one(z), np.log(special.kve(1.0, z)), rtol=1e-13
    )
