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


def test_xi_1h_cs_zero_n_c_is_undefined_not_zero():
    """Normalizing by a vanishing tracer density gives 0/0, which is NaN.

    Reporting it as zero is indistinguishable from a real null correlation.
    The total stays well defined because such a component enters weighted by
    the same vanishing density -- see the all-centrals limit in
    ``test_halo_model.py``.
    """
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 1.0, 1.0])
    NcNs = np.array([0.5, 1.0, 1.5])
    u_s_r = np.ones((3, 4))
    out = xi_1h_cs(logM, dn, NcNs, u_s_r, n_c=0.0, n_s=0.5)
    assert np.all(np.isnan(out))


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


from annyun.kernels import xi_2h_cc, P_2h_cs, P_2h_ss


def test_xi_2h_cc_separable_check():
    """If xi_hh[i,j,r] = a(r) * b(i)*b(j), then xi_2h_cc(r) = (1/n_c^2) * (int_w_b)^2 * a(r)."""
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 2.0, 3.0])
    Nc = np.array([0.5, 0.7, 0.9])
    b = np.array([0.1, 0.2, 0.4])
    a = np.array([1.0, 2.0, 3.0, 4.0])
    xi_hh = (b[:, None, None] * b[None, :, None]) * a[None, None, :]

    n_c = 1.234
    out = xi_2h_cc(logM, dn, Nc, xi_hh, n_c=n_c)

    w = dn * Nc * b
    W = np.trapezoid(w, logM)
    expected = (W ** 2) * a / n_c ** 2
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def test_P_2h_cs_separable_check():
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 2.0, 3.0])
    Nc = np.array([0.5, 0.7, 0.9])
    Ns = np.array([0.0, 1.5, 4.0])
    u_s_k = np.array([
        [0.9, 0.5, 0.1],
        [0.95, 0.6, 0.2],
        [1.0, 0.7, 0.3],
    ])
    b = np.array([0.1, 0.2, 0.4])
    a = np.array([10.0, 20.0, 30.0])
    P_hh = (b[:, None, None] * b[None, :, None]) * a[None, None, :]
    n_c, n_s = 0.8, 1.2

    out = P_2h_cs(logM, dn, Nc, Ns, u_s_k, P_hh, n_c=n_c, n_s=n_s)

    w1 = dn * Nc * b
    W1 = np.trapezoid(w1, logM)
    inner = (dn * Ns * b)[:, None] * u_s_k
    W2_k = np.trapezoid(inner, logM, axis=0)
    expected = W1 * W2_k * a / (n_c * n_s)
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def test_P_2h_ss_symmetric_separable_check():
    logM = np.array([12.0, 13.0, 14.0])
    dn = np.array([1.0, 2.0, 3.0])
    Ns = np.array([0.0, 1.5, 4.0])
    u_s_k = np.array([
        [0.9, 0.5, 0.1],
        [0.95, 0.6, 0.2],
        [1.0, 0.7, 0.3],
    ])
    b = np.array([0.1, 0.2, 0.4])
    a = np.array([10.0, 20.0, 30.0])
    P_hh = (b[:, None, None] * b[None, :, None]) * a[None, None, :]
    n_s = 1.2

    out = P_2h_ss(logM, dn, Ns, u_s_k, P_hh, n_s=n_s)

    inner = (dn * Ns * b)[:, None] * u_s_k
    W = np.trapezoid(inner, logM, axis=0)
    expected = W ** 2 * a / n_s ** 2
    np.testing.assert_allclose(out, expected, rtol=1e-12)
