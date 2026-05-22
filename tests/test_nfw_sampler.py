import numpy as np
import pytest

from annyun._nfw_sampler import sample_nfw_radius, _mu


def test_mu_endpoints():
    assert _mu(0.0) == pytest.approx(0.0)
    # μ(c=5) = ln(6) - 5/6
    assert _mu(5.0) == pytest.approx(np.log(6.0) - 5.0 / 6.0, rel=1e-12)


def test_inverse_cdf_endpoint_u0_is_zero():
    """u=0 must give r=0 exactly (independent of c, R_h)."""
    c = np.array([5.0, 5.0, 5.0])
    R_h = np.array([1.0, 2.0, 3.0])
    u = np.zeros(3)
    r = sample_nfw_radius(u, c, R_h)
    np.testing.assert_array_equal(r, np.zeros(3))


def test_inverse_cdf_endpoint_u1_is_R_h():
    """u=1 must give r=R_h exactly (independent of c)."""
    c = np.array([1.0, 5.0, 30.0])
    R_h = np.array([1.0, 2.0, 3.0])
    u = np.ones(3)
    r = sample_nfw_radius(u, c, R_h)
    np.testing.assert_allclose(r, R_h, rtol=1e-12)


def test_newton_converges_for_wide_c_range():
    """For c ∈ {1, 3, 10, 30, 100}, residual must be < 1e-10 after default iters."""
    rng = np.random.default_rng(0)
    for c_val in [1.0, 3.0, 10.0, 30.0, 100.0]:
        n = 1000
        u = rng.uniform(size=n)
        c = np.full(n, c_val)
        R_h = np.ones(n)
        r = sample_nfw_radius(u, c, R_h)
        # back-check: μ(r·c/R_h) / μ(c) should equal u
        x = r * c / R_h
        residual = np.abs(_mu(x) - u * _mu(c)) / _mu(c)
        assert residual.max() < 1e-10, (
            f"c={c_val}: max relative residual {residual.max():.2e}"
        )


def test_inverse_cdf_distribution_matches_nfw_pdf():
    """Chi-square fit of histogram(r/R_h) against analytic NFW PDF for c=5."""
    rng = np.random.default_rng(0)
    n = 200_000
    c_val = 5.0
    u = rng.uniform(size=n)
    c = np.full(n, c_val)
    R_h = np.ones(n)
    r = sample_nfw_radius(u, c, R_h)

    n_bins = 30
    y_edges = np.linspace(0.0, 1.0, n_bins + 1)
    obs, _ = np.histogram(r / R_h[0], bins=y_edges)

    F_lo = _mu(y_edges[:-1] * c_val) / _mu(c_val)
    F_hi = _mu(y_edges[1:] * c_val) / _mu(c_val)
    expected = n * (F_hi - F_lo)

    chi2 = np.sum((obs - expected) ** 2 / expected)
    dof = n_bins - 1
    upper = dof + 3 * np.sqrt(2 * dof)
    assert chi2 < upper, f"chi2={chi2:.1f} > 3sigma upper {upper:.1f} (dof={dof})"
