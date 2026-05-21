import numpy as np
import pytest
from annyun.kernels import xi_1h_cs, xi_1h_ss


def test_xi_1h_cs_zero_for_zero_NcNs():
    logM = np.linspace(11, 15, 5)
    dn = np.ones_like(logM)
    NcNs = np.zeros_like(logM)
    u_s_r = np.ones((5, 10))
    out = xi_1h_cs(logM, dn, NcNs, u_s_r, n_c=1.0, n_s=1.0)
    np.testing.assert_array_equal(out, np.zeros(10))


def test_xi_1h_cs_one_mass_bin_limit():
    """Trapezoidal integral of tent [0, 1, 0] on uniform logM (dx=1).

    np.trapezoid([0,1,0], dx=1) == 1.0 (two triangles, each area 0.5).
    So the expected result is 1.0 * u_s_r[1] / (n_c * n_s).
    """
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 1.0, 1.0])
    u_s_r = np.array([
        [1.0, 2.0, 3.0],
        [10.0, 20.0, 30.0],
        [100.0, 200.0, 300.0],
    ])
    NcNs = np.array([0.0, 1.0, 0.0])
    n_c, n_s = 0.5, 0.5
    out = xi_1h_cs(logM, dn, NcNs, u_s_r, n_c=n_c, n_s=n_s)
    expected = (1.0 * u_s_r[1]) / (n_c * n_s)
    np.testing.assert_allclose(out, expected)


def test_xi_1h_cs_zero_n_c_returns_zeros():
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 1.0, 1.0])
    NcNs = np.array([0.5, 1.0, 1.5])
    u_s_r = np.ones((3, 4))
    out = xi_1h_cs(logM, dn, NcNs, u_s_r, n_c=0.0, n_s=0.5)
    np.testing.assert_array_equal(out, np.zeros(4))


def test_xi_1h_ss_matches_hand_computation():
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 2.0, 1.0])
    NsNs = np.array([0.0, 4.0, 9.0])
    lam = np.array([
        [0.1, 0.2],
        [1.0, 2.0],
        [10.0, 20.0],
    ])
    n_s = 0.5
    out = xi_1h_ss(logM, dn, NsNs, lam, n_s=n_s)
    integrand = (dn * NsNs)[:, None] * lam
    expected = np.trapezoid(integrand, logM, axis=0) / n_s ** 2
    np.testing.assert_allclose(out, expected)
